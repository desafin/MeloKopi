//! The Rust code against the Python reference implementation.
//!
//! `tools/fixtures/make_fixtures.py` ran the reference on the inputs in `tests/fixtures` and
//! wrote down what it computed. Here the same inputs go through the Rust code. Integers, text
//! and file bytes must be equal. Floats must be the same number down to the last bit.
//!
//! One kind of file is not compared byte for byte: a project whose text the reference wrapped
//! in a way that does not read back (see `reads_back` in the fixture script). For those the
//! Rust file has to read back correctly instead.

mod support;

use melokopi_core::midi;
use melokopi_core::notes::{PhraseNote, append_chunk_notes, drop_faint_notes};
use melokopi_core::slicer::{Chunk, Slicer, SlicerOptions};
use melokopi_core::timeline::{fit_grid, to_tick_notes, tone_name};
use melokopi_core::ustx::{self, Project, WaveTrack};
use serde::Deserialize;
use support::{GridSpec, Report, fixture, raw_notes, signal, tick_notes};
use yaml_rust2::YamlLoader;

// ---------------------------------------------------------------------------------------------
// Timeline

#[derive(Deserialize)]
struct Timeline {
    fits: Vec<FitCase>,
    placements: Vec<PlacementCase>,
    tone_names: Vec<(i32, String)>,
}

#[derive(Deserialize)]
struct FitCase {
    name: String,
    beats: Vec<f64>,
    downbeats: Vec<f64>,
    bpm: Option<f64>,
    follow: Option<bool>,
    error: Option<String>,
    fit: Option<Fit>,
}

#[derive(Deserialize)]
struct Fit {
    grid: GridSpec,
    beat_count: usize,
    residual_ms: f64,
    steady: bool,
    follows_beats: bool,
    agreement: Option<f64>,
    audio_start_tick: i64,
    ticks_per_bar: i64,
    bpm_range: (f64, f64),
    /// `(seconds, exact tick, nearest tick)`
    ticks: Vec<(f64, f64, i64)>,
    /// `(tick, seconds)`
    seconds: Vec<(f64, f64)>,
}

#[derive(Deserialize)]
struct PlacementCase {
    grid: GridSpec,
    notes: Vec<(f64, f64, f64)>,
    quantize: Option<u32>,
    transpose: i32,
    error: Option<String>,
    placed: Option<Vec<(i64, i64, u8)>>,
}

#[test]
fn grids_are_fitted_like_the_reference() {
    let timeline: Timeline = fixture("timeline.json");
    assert!(timeline.fits.len() > 80);
    let mut report = Report::default();
    for case in &timeline.fits {
        let name = &case.name;
        let result = fit_grid(&case.beats, &case.downbeats, case.bpm, case.follow);
        let Some(want) = &case.fit else {
            assert!(
                case.error.is_some(),
                "{name}: the fixture has neither a fit nor an error"
            );
            report.check(result.is_err(), || {
                format!("{name}: the reference fails, Rust does not")
            });
            continue;
        };
        let fit = match result {
            Ok(fit) => fit,
            Err(error) => {
                report.check(false, || format!("{name}: {error}"));
                continue;
            }
        };
        let grid = &fit.grid;
        report.exact(&format!("{name}: bpm"), grid.bpm(), want.grid.bpm);
        report.exact(&format!("{name}: origin"), grid.origin(), want.grid.origin);
        report.equal(
            &format!("{name}: beats per bar"),
            grid.beats_per_bar(),
            want.grid.beats_per_bar,
        );
        report.equal(
            &format!("{name}: number of tempo changes"),
            grid.changes().len(),
            want.grid.changes.len(),
        );
        for (i, (got, want)) in grid.changes().iter().zip(&want.grid.changes).enumerate() {
            report.equal(&format!("{name}: tick of tempo change {i}"), got.0, want.0);
            report.exact(&format!("{name}: tempo change {i}"), got.1, want.1);
        }
        report.equal(
            &format!("{name}: beat count"),
            fit.beat_count,
            want.beat_count,
        );
        report.exact(
            &format!("{name}: residual"),
            fit.residual_ms,
            want.residual_ms,
        );
        report.equal(&format!("{name}: steady"), fit.steady, want.steady);
        report.equal(
            &format!("{name}: follows beats"),
            fit.follows_beats,
            want.follows_beats,
        );
        report.equal(
            &format!("{name}: has agreement"),
            fit.agreement.is_some(),
            want.agreement.is_some(),
        );
        if let (Some(got), Some(want)) = (fit.agreement, want.agreement) {
            report.exact(&format!("{name}: agreement"), got, want);
        }
        report.equal(
            &format!("{name}: audio start"),
            grid.audio_start_tick(),
            want.audio_start_tick,
        );
        report.equal(
            &format!("{name}: ticks per bar"),
            grid.ticks_per_bar(),
            want.ticks_per_bar,
        );
        let (slowest, fastest) = grid.bpm_range();
        report.exact(&format!("{name}: slowest"), slowest, want.bpm_range.0);
        report.exact(&format!("{name}: fastest"), fastest, want.bpm_range.1);
        for &(seconds, exact, nearest) in &want.ticks {
            report.exact(
                &format!("{name}: exact tick of {seconds} s"),
                grid.exact_tick(seconds),
                exact,
            );
            report.equal(
                &format!("{name}: tick of {seconds} s"),
                grid.tick(seconds),
                nearest,
            );
        }
        for &(tick, seconds) in &want.seconds {
            report.exact(
                &format!("{name}: time of tick {tick}"),
                grid.seconds(tick),
                seconds,
            );
        }
    }
    report.finish();
}

#[test]
fn notes_are_placed_like_the_reference() {
    let timeline: Timeline = fixture("timeline.json");
    assert!(timeline.placements.len() > 30);
    let mut report = Report::default();
    for (number, case) in timeline.placements.iter().enumerate() {
        let grid = case.grid.build();
        let result = to_tick_notes(
            &raw_notes(&case.notes),
            &grid,
            case.quantize,
            case.transpose,
        );
        match (&case.placed, result) {
            (Some(want), Ok(placed)) => {
                report.equal(&format!("placement {number}"), placed, tick_notes(want));
            }
            (None, Err(_)) => {
                assert!(case.error.is_some());
                report.check(true, String::new);
            }
            (Some(_), Err(error)) => report.check(false, || format!("placement {number}: {error}")),
            (None, Ok(_)) => report.check(false, || {
                format!("placement {number}: the reference fails, Rust does not")
            }),
        }
    }
    report.finish();
}

#[test]
fn tones_are_named_like_the_reference() {
    let timeline: Timeline = fixture("timeline.json");
    for (tone, name) in &timeline.tone_names {
        assert_eq!(&tone_name(*tone), name);
    }
}

// ---------------------------------------------------------------------------------------------
// Slicer and notes

#[derive(Deserialize)]
struct SlicerCase {
    name: String,
    sample_rate: u32,
    seed: u64,
    segments: Vec<(usize, i64)>,
    options: SlicerSettings,
    chunks: Vec<(usize, usize, bool)>,
}

#[derive(Deserialize, Default)]
struct SlicerSettings {
    threshold_db: Option<f64>,
    min_length: Option<u32>,
    min_interval: Option<u32>,
    hop_size: Option<u32>,
    max_sil_kept: Option<u32>,
    max_length: Option<u32>,
}

impl SlicerSettings {
    fn options(&self) -> SlicerOptions {
        let default = SlicerOptions::default();
        SlicerOptions {
            threshold_db: self.threshold_db.unwrap_or(default.threshold_db),
            min_length: self.min_length.unwrap_or(default.min_length),
            min_interval: self.min_interval.unwrap_or(default.min_interval),
            hop_size: self.hop_size.unwrap_or(default.hop_size),
            max_sil_kept: self.max_sil_kept.unwrap_or(default.max_sil_kept),
            max_length: self.max_length.unwrap_or(default.max_length),
        }
    }
}

#[test]
fn recordings_are_sliced_like_the_reference() {
    let cases: Vec<SlicerCase> = fixture("slicer.json");
    assert!(cases.len() >= 30);
    let mut report = Report::default();
    for case in &cases {
        let samples = signal(case.seed, &case.segments);
        let slicer = Slicer::with_options(case.sample_rate, case.options.options())
            .expect("the fixture holds valid settings");
        let chunks: Vec<(usize, usize, bool)> = slicer
            .slice(&samples)
            .iter()
            .map(|chunk| (chunk.start, chunk.len, chunk.forced))
            .collect();
        report.equal(&case.name, chunks, case.chunks.clone());
    }
    report.finish();
}

#[derive(Deserialize)]
struct Notes {
    faint: Vec<FaintCase>,
    phrases: Vec<PhraseCase>,
}

#[derive(Deserialize)]
struct FaintCase {
    sample_rate: u32,
    seed: u64,
    segments: Vec<(usize, i64)>,
    notes: Vec<(f64, f64, f64)>,
    kept: Vec<usize>,
    dropped: usize,
}

#[derive(Deserialize)]
struct PhraseCase {
    sample_rate: u32,
    calls: Vec<PhraseCall>,
    notes: Vec<(f64, f64, f64)>,
}

#[derive(Deserialize)]
struct PhraseCall {
    start: usize,
    forced: bool,
    result: Vec<(f64, f64, bool)>,
}

#[test]
fn faint_notes_are_dropped_like_the_reference() {
    let fixture: Notes = fixture("notes.json");
    let mut report = Report::default();
    let mut dropped_anywhere = 0;
    for (number, case) in fixture.faint.iter().enumerate() {
        let mono = signal(case.seed, &case.segments);
        let notes = raw_notes(&case.notes);
        let (kept, dropped) = drop_faint_notes(&notes, &mono, case.sample_rate);
        let want: Vec<_> = case.kept.iter().map(|&i| notes[i]).collect();
        report.equal(&format!("faint notes {number}: kept"), kept, want);
        report.equal(
            &format!("faint notes {number}: dropped"),
            dropped,
            case.dropped,
        );
        dropped_anywhere += case.dropped;
    }
    assert!(
        dropped_anywhere > 20,
        "the fixture should exercise dropping"
    );
    report.finish();
}

#[test]
fn phrases_are_joined_like_the_reference() {
    let fixture: Notes = fixture("notes.json");
    let mut report = Report::default();
    for (number, case) in fixture.phrases.iter().enumerate() {
        let mut notes = Vec::new();
        for call in &case.calls {
            let chunk = Chunk {
                start: call.start,
                len: 1,
                forced: call.forced,
            };
            let result: Vec<PhraseNote> = call
                .result
                .iter()
                .map(|&(duration, pitch, voiced)| PhraseNote::new(duration, pitch, voiced))
                .collect();
            append_chunk_notes(&mut notes, &chunk, &result, case.sample_rate);
        }
        report.equal(
            &format!("phrases {number}: note count"),
            notes.len(),
            case.notes.len(),
        );
        for (i, (got, want)) in notes.iter().zip(&case.notes).enumerate() {
            report.exact(
                &format!("phrases {number}: start of note {i}"),
                got.start,
                want.0,
            );
            report.exact(
                &format!("phrases {number}: end of note {i}"),
                got.end,
                want.1,
            );
            report.exact(
                &format!("phrases {number}: pitch of note {i}"),
                got.pitch,
                want.2,
            );
        }
    }
    report.finish();
}

// ---------------------------------------------------------------------------------------------
// Files

#[derive(Deserialize)]
struct Outputs {
    ustx: Vec<UstxCase>,
    midi: Vec<MidiCase>,
}

/// Free text, either as it is or as the recipe for a long one.
#[derive(Deserialize)]
#[serde(untagged)]
enum Text {
    Plain(String),
    Repeated {
        repeat: String,
        length: usize,
        tail: String,
    },
}

impl Text {
    fn expand(&self) -> String {
        match self {
            Text::Plain(text) => text.clone(),
            Text::Repeated {
                repeat,
                length,
                tail,
            } => {
                let mut text: String = repeat.chars().cycle().take(*length).collect();
                text.push_str(tail);
                text
            }
        }
    }
}

#[derive(Deserialize)]
struct UstxCase {
    name: Text,
    comment: Text,
    grid: GridSpec,
    notes: Vec<(i64, i64, u8)>,
    lyric: Text,
    waves: Vec<(Text, Text, f64, bool)>,
    /// Whether the reference's own file gives the free text back when it is read.
    reads_back: bool,
    text: Option<String>,
    length: Option<usize>,
    hash: Option<String>,
}

#[derive(Deserialize)]
struct MidiCase {
    grid: GridSpec,
    notes: Vec<(i64, i64, u8)>,
    lyric: String,
    hex: Option<String>,
    error: Option<String>,
}

/// 64-bit FNV-1a hash as 16 hex digits, as `fnv1a` in the fixture script.
fn fnv1a(data: &[u8]) -> String {
    let mut value: u64 = 0xCBF2_9CE4_8422_2325;
    for &byte in data {
        value = (value ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3);
    }
    format!("{value:016x}")
}

/// Where two texts first differ, for a readable failure message.
fn first_difference(got: &str, want: &str) -> String {
    let at = got
        .bytes()
        .zip(want.bytes())
        .position(|(a, b)| a != b)
        .unwrap_or(got.len().min(want.len()));
    let around = |text: &str| {
        let from = (0..=at.saturating_sub(40))
            .rev()
            .find(|&i| text.is_char_boundary(i))
            .unwrap_or(0);
        let to = (at + 40).min(text.len());
        let to = (to..=text.len())
            .find(|&i| text.is_char_boundary(i))
            .unwrap_or(text.len());
        text[from..to].to_owned()
    };
    format!(
        "at byte {at}: got {:?}, the reference has {:?}",
        around(got),
        around(want)
    )
}

/// The free text of a project as a YAML reader finds it in the file: name, comment, the
/// lyrics of all notes, track names, and names and paths of the audio parts.
fn texts_read_back(text: &str) -> Result<Vec<String>, String> {
    let documents = YamlLoader::load_from_str(text).map_err(|error| error.to_string())?;
    let doc = documents.first().ok_or("the file is empty")?;
    let list = |node: &yaml_rust2::Yaml| node.as_vec().cloned().unwrap_or_default();
    let mut found = Vec::new();
    let mut take = |node: &yaml_rust2::Yaml| match node.as_str() {
        Some(text) => {
            found.push(text.to_owned());
            Ok(())
        }
        None => Err(format!("expected text, found {node:?}")),
    };
    take(&doc["name"])?;
    take(&doc["comment"])?;
    for note in list(&doc["voice_parts"][0]["notes"]) {
        take(&note["lyric"])?;
    }
    for track in list(&doc["tracks"]) {
        take(&track["track_name"])?;
    }
    for part in list(&doc["wave_parts"]) {
        take(&part["name"])?;
        take(&part["relative_path"])?;
    }
    Ok(found)
}

#[test]
fn projects_are_written_like_the_reference() {
    let outputs: Outputs = fixture("outputs.json");
    assert!(outputs.ustx.len() > 100);
    let mut report = Report::default();
    let mut repaired = 0;
    for (number, case) in outputs.ustx.iter().enumerate() {
        let waves: Vec<WaveTrack> = case
            .waves
            .iter()
            .map(|(name, path, duration_ms, muted)| {
                WaveTrack::new(name.expand(), path.expand(), *duration_ms).muted(*muted)
            })
            .collect();
        let project = Project::new(
            case.name.expand(),
            case.grid.build(),
            tick_notes(&case.notes),
        )
        .lyric(case.lyric.expand())
        .wave_tracks(waves)
        .comment(case.comment.expand());
        let text = ustx::dumps(&project);

        // Whatever the bytes, a reader must get the project's text back out of the file.
        let mut want = vec![project.name.clone(), project.comment.clone()];
        want.extend(project.notes.iter().map(|_| project.lyric.clone()));
        want.push("Vocal".to_owned());
        want.extend(project.wave_tracks.iter().map(|wave| wave.name.clone()));
        for wave in &project.wave_tracks {
            let file_name = wave
                .relative_path
                .split('/')
                .rfind(|part| !part.is_empty() && *part != ".");
            want.push(file_name.unwrap_or("").to_owned());
            want.push(wave.relative_path.clone());
        }
        match texts_read_back(&text) {
            Ok(found) => report.check(found == want, || {
                format!("project {number}: its text does not read back")
            }),
            Err(error) => report.check(false, || format!("project {number}: {error}")),
        }

        if !case.reads_back {
            // The reference's file is broken here, so being equal to it would be wrong.
            repaired += 1;
            continue;
        }
        match (&case.text, &case.length, &case.hash) {
            (Some(want), _, _) => {
                report.check(&text == want, || {
                    format!("project {number}: {}", first_difference(&text, want))
                });
            }
            (None, Some(length), Some(hash)) => {
                report.equal(&format!("project {number}: length"), text.len(), *length);
                report.equal(
                    &format!("project {number}: hash"),
                    fnv1a(text.as_bytes()),
                    hash.clone(),
                );
            }
            _ => panic!("project {number}: the fixture has neither the text nor its hash"),
        }
    }
    assert!(
        repaired > 0,
        "the fixture should hold text the reference wraps wrongly"
    );
    report.finish();
}

#[test]
fn midi_files_are_written_like_the_reference() {
    let outputs: Outputs = fixture("outputs.json");
    assert!(outputs.midi.len() > 30);
    let mut report = Report::default();
    let mut refused = 0;
    for (number, case) in outputs.midi.iter().enumerate() {
        let result = midi::to_bytes(&tick_notes(&case.notes), &case.grid.build(), &case.lyric);
        match (&case.hex, result) {
            (Some(want), Ok(bytes)) => {
                let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
                report.check(&hex == want, || {
                    format!("midi {number}: {}", first_difference(&hex, want))
                });
            }
            (None, Err(_)) => {
                assert!(case.error.is_some());
                refused += 1;
                report.check(true, String::new);
            }
            (Some(_), Err(error)) => report.check(false, || format!("midi {number}: {error}")),
            (None, Ok(_)) => {
                report.check(false, || {
                    format!("midi {number}: the reference fails, Rust does not")
                });
            }
        }
    }
    assert!(
        refused >= 4,
        "the fixture should hold melodies MIDI cannot express"
    );
    report.finish();
}
