//! The files MeloKopi writes: .ustx and .mid. Ported from `tests/test_outputs.py`.
//!
//! The files are read back with independent YAML and MIDI readers, to check what they mean
//! and not only how they are spelled.

mod support;

use std::path::PathBuf;

use melokopi_core::timeline::{Grid, TickNote, fit_grid};
use melokopi_core::ustx::{self, Project, WaveTrack};
use melokopi_core::{midi, timeline};
use midly::{MetaMessage, MidiMessage, Smf, Timing, TrackEventKind};
use support::{cumsum, linspace};
use yaml_rust2::{Yaml, YamlLoader};

fn grid() -> Grid {
    Grid::new(128.0, -0.5, 4, vec![]).unwrap()
}

fn notes() -> Vec<TickNote> {
    vec![
        TickNote::new(1920, 240, 64),
        TickNote::new(2160, 480, 66),
        TickNote::new(4000, 100, 59),
    ]
}

fn load(text: &str) -> Yaml {
    let mut documents = YamlLoader::load_from_str(text).expect("the project is valid YAML");
    assert_eq!(documents.len(), 1);
    documents.remove(0)
}

fn list(node: &Yaml) -> &[Yaml] {
    node.as_vec().expect("a list")
}

/// A file in a folder that Cargo keeps for the tests of this crate.
fn scratch(name: &str) -> PathBuf {
    let folder = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("outputs");
    std::fs::create_dir_all(&folder).unwrap();
    folder.join(name)
}

/// The melody and the tempo changes of a MIDI file, by tick.
struct Melody {
    ticks_per_beat: u16,
    notes: Vec<TickNote>,
    /// `(tick, microseconds per quarter note)`
    tempos: Vec<(i64, u32)>,
    lyrics: Vec<String>,
}

fn read_midi(bytes: &[u8]) -> Melody {
    let song = Smf::parse(bytes).expect("a valid MIDI file");
    let Timing::Metrical(ticks_per_beat) = song.header.timing else {
        panic!("the file does not count time in ticks per beat");
    };
    assert_eq!(song.tracks.len(), 1);
    let mut melody = Melody {
        ticks_per_beat: ticks_per_beat.as_int(),
        notes: Vec::new(),
        tempos: Vec::new(),
        lyrics: Vec::new(),
    };
    let mut now = 0i64;
    let mut started = std::collections::HashMap::new();
    for event in &song.tracks[0] {
        now += i64::from(event.delta.as_int());
        match event.kind {
            TrackEventKind::Meta(MetaMessage::Tempo(tempo)) => {
                melody.tempos.push((now, tempo.as_int()))
            }
            TrackEventKind::Meta(MetaMessage::Lyric(text)) => {
                melody
                    .lyrics
                    .push(String::from_utf8(text.to_vec()).expect("UTF-8 lyrics"));
            }
            TrackEventKind::Midi {
                message: MidiMessage::NoteOn { key, .. },
                ..
            } => {
                started.insert(key.as_int(), now);
            }
            TrackEventKind::Midi {
                message: MidiMessage::NoteOff { key, .. },
                ..
            } => {
                let begin = started
                    .remove(&key.as_int())
                    .expect("a note that was started");
                melody
                    .notes
                    .push(TickNote::new(begin, now - begin, key.as_int()));
            }
            _ => {}
        }
    }
    assert_eq!(
        song.tracks[0].last().map(|event| event.kind),
        Some(TrackEventKind::Meta(MetaMessage::EndOfTrack))
    );
    melody
}

/// Beats per minute of a MIDI tempo, as `mido.tempo2bpm`.
fn tempo_bpm(tempo: u32) -> f64 {
    60.0 * 1e6 / f64::from(tempo)
}

#[test]
fn ustx_has_the_fields_openutau_reads() {
    let waves = vec![
        WaveTrack::new("Instrumental", "instrumental.wav", 200_000.0),
        WaveTrack::new("Original vocal (reference)", "vocals.wav", 200_000.0).muted(true),
    ];
    let project = Project::new("My Song", grid(), notes())
        .lyric("ら")
        .wave_tracks(waves);
    let doc = load(&ustx::dumps(&project));

    assert_eq!(doc["name"].as_str(), Some("My Song"));
    assert_eq!(doc["ustx_version"].as_str(), Some("0.6")); // a string, not the number 0.6
    assert_eq!(doc["resolution"].as_i64(), Some(480));
    let tempos = list(&doc["tempos"]);
    assert_eq!(tempos.len(), 1);
    assert_eq!(tempos[0]["position"].as_i64(), Some(0));
    assert_eq!(tempos[0]["bpm"].as_f64(), Some(128.0));
    let signatures = list(&doc["time_signatures"]);
    assert_eq!(signatures.len(), 1);
    assert_eq!(signatures[0]["bar_position"].as_i64(), Some(0));
    assert_eq!(signatures[0]["beat_per_bar"].as_i64(), Some(4));
    assert_eq!(signatures[0]["beat_unit"].as_i64(), Some(4));

    let tracks = list(&doc["tracks"]);
    let names: Vec<_> = tracks
        .iter()
        .map(|t| t["track_name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        ["Vocal", "Instrumental", "Original vocal (reference)"]
    );
    let muted: Vec<_> = tracks
        .iter()
        .map(|t| t["mute"].as_bool().unwrap())
        .collect();
    assert_eq!(muted, [false, false, true]);
    assert!(tracks[0]["singer"].is_badvalue()); // left for the user to choose

    let parts = list(&doc["voice_parts"]);
    assert_eq!(parts.len(), 1);
    let part = &parts[0];
    assert_eq!(
        (part["track_no"].as_i64(), part["position"].as_i64()),
        (Some(0), Some(0))
    );
    // Whole bars covering the last note (ends at 4100).
    assert_eq!(part["duration"].as_i64(), Some(3 * 1920));
    let written: Vec<_> = list(&part["notes"])
        .iter()
        .map(|n| {
            let field = |name: &str| n[name].as_i64().unwrap();
            (field("position"), field("duration"), field("tone"))
        })
        .collect();
    assert_eq!(written, [(1920, 240, 64), (2160, 480, 66), (4000, 100, 59)]);
    for note in list(&part["notes"]) {
        assert_eq!(note["lyric"].as_str(), Some("ら"));
        assert_eq!(note["pitch"]["snap_first"].as_bool(), Some(true));
        let shapes: Vec<_> = list(&note["pitch"]["data"])
            .iter()
            .map(|p| p["shape"].as_str().unwrap())
            .collect();
        assert_eq!(shapes, ["io", "io"]);
        let vibrato: Vec<_> = note["vibrato"]
            .as_hash()
            .unwrap()
            .keys()
            .map(|k| k.as_str().unwrap())
            .collect();
        assert_eq!(
            vibrato,
            [
                "length", "period", "depth", "in", "out", "shift", "drift", "vol_link"
            ]
        );
    }

    let wave_parts = list(&doc["wave_parts"]);
    let track_numbers: Vec<_> = wave_parts
        .iter()
        .map(|w| w["track_no"].as_i64().unwrap())
        .collect();
    assert_eq!(track_numbers, [1, 2]);
    assert_eq!(grid().audio_start_tick(), 512);
    for wave in wave_parts {
        // The audio starts where time zero of the recording falls on the grid.
        assert_eq!(wave["position"].as_i64(), Some(512));
        assert_eq!(wave["file_duration_ms"].as_f64(), Some(200_000.0));
    }
    assert_eq!(
        wave_parts[0]["relative_path"].as_str(),
        Some("instrumental.wav")
    );
}

#[test]
fn ustx_survives_awkward_text() {
    let name = "Song: \"quoted\" #1 - [live]";
    for lyric in ["+", "no", "null", "1", "a: b", "- x", "'", "\"", "\\", "라"] {
        let project = Project::new(name, grid(), notes()[..1].to_vec()).lyric(lyric);
        let doc = load(&ustx::dumps(&project));
        assert_eq!(doc["name"].as_str(), Some(name));
        assert_eq!(
            doc["voice_parts"][0]["notes"][0]["lyric"].as_str(),
            Some(lyric)
        );
    }
}

#[test]
fn ustx_survives_text_that_has_to_be_escaped_or_wrapped() {
    let long = "lorem ipsum dolor sit amet ".repeat(400);
    let quotes = "one two 'three' four \"five\" six  seven\teight ".repeat(200);
    for text in [
        "tab\there",
        "line\nbreak",
        "\r\n",
        "\0\u{7}\u{1b}\u{7f}",
        "\u{85}\u{a0}\u{2028}\u{2029}\u{feff}",
        "😀🎵",
        "  two  spaces  ",
        "",
        long.as_str(),
        quotes.as_str(),
    ] {
        let waves = vec![WaveTrack::new(text, format!("stems/{text}"), 1000.0)];
        let project = Project::new(text, grid(), notes()[..1].to_vec())
            .lyric(text)
            .comment(text)
            .wave_tracks(waves);
        let doc = load(&ustx::dumps(&project));
        assert_eq!(doc["name"].as_str(), Some(text));
        assert_eq!(doc["comment"].as_str(), Some(text));
        assert_eq!(
            doc["voice_parts"][0]["notes"][0]["lyric"].as_str(),
            Some(text)
        );
        assert_eq!(doc["tracks"][1]["track_name"].as_str(), Some(text));
        // The part is named after the file, which is the folder when the file has no name.
        let file_name = if text.is_empty() { "stems" } else { text };
        assert_eq!(doc["wave_parts"][0]["name"].as_str(), Some(file_name));
        assert_eq!(
            doc["wave_parts"][0]["relative_path"].as_str(),
            Some(format!("stems/{text}").as_str())
        );
    }
}

#[test]
fn ustx_without_notes_is_still_a_project() {
    let project = Project::new("Empty", Grid::new(120.0, 0.0, 3, vec![]).unwrap(), vec![]);
    let doc = load(&ustx::dumps(&project));
    assert!(list(&doc["voice_parts"][0]["notes"]).is_empty());
    assert_eq!(doc["voice_parts"][0]["duration"].as_i64(), Some(3 * 480));
    assert!(list(&doc["wave_parts"]).is_empty());
}

#[test]
fn ustx_file_is_utf8() {
    let path = scratch("노래.ustx");
    ustx::write(&path, &Project::new("노래", grid(), notes()).lyric("라")).unwrap();
    assert!(std::fs::read_to_string(&path).unwrap().contains('라'));
}

#[test]
fn ustx_comment_names_melokopi() {
    let project = Project::new("Song", grid(), notes());
    assert_eq!(
        project.comment,
        format!("Generated by MeloKopi {}", env!("CARGO_PKG_VERSION"))
    );
    assert_eq!(project.lyric, "la");
    assert_eq!(
        load(&ustx::dumps(&project))["comment"].as_str(),
        Some(project.comment.as_str())
    );
}

#[test]
fn midi_uses_the_same_ticks() {
    let path = scratch("melody.mid");
    midi::write(&path, &notes(), &grid(), "la").unwrap();

    let song = read_midi(&std::fs::read(&path).unwrap());
    assert_eq!(i64::from(song.ticks_per_beat), timeline::TICKS_PER_BEAT);
    assert_eq!(song.notes, notes());
    assert_eq!(song.tempos.len(), 1);
    assert_eq!(tempo_bpm(song.tempos[0].1), 128.0);
    assert_eq!(song.lyrics, ["la", "la", "la"]);
}

#[test]
fn tempo_changes_reach_both_files() {
    let grid = Grid::new(100.0, 0.0, 4, vec![(1920, 96.5), (3840, 104.25)]).unwrap();
    let doc = load(&ustx::dumps(&Project::new("Rubato", grid.clone(), notes())));
    let tempos: Vec<_> = list(&doc["tempos"])
        .iter()
        .map(|t| (t["position"].as_i64().unwrap(), t["bpm"].as_f64().unwrap()))
        .collect();
    assert_eq!(tempos, [(0, 100.0), (1920, 96.5), (3840, 104.25)]);
    assert_eq!(doc["bpm"].as_f64(), Some(100.0));

    let song = read_midi(&midi::to_bytes(&notes(), &grid, "la").unwrap());
    let tempos: Vec<_> = song
        .tempos
        .iter()
        .map(|&(tick, tempo)| (tick, (tempo_bpm(tempo) * 100.0).round() / 100.0))
        .collect();
    assert_eq!(tempos, [(0, 100.0), (1920, 96.5), (3840, 104.25)]);
}

#[test]
fn grids_fitted_from_beats_can_be_written() {
    let steady: Vec<f64> = (0..64).map(|k| 0.3 + 0.5 * f64::from(k)).collect();
    let periods: Vec<f64> = linspace(72.0, 66.0, 199)
        .iter()
        .map(|bpm| 60.0 / bpm)
        .collect();
    let wandering: Vec<f64> = std::iter::once(0.0)
        .chain(cumsum(&periods))
        .map(|t| 0.4 + t)
        .collect();
    for beats in [steady, wandering] {
        let downbeats: Vec<f64> = beats.iter().step_by(4).copied().collect();
        let grid = fit_grid(&beats, &downbeats, None, None).unwrap().grid;
        let doc = load(&ustx::dumps(&Project::new("Song", grid.clone(), notes())));
        assert_eq!(list(&doc["tempos"]).len(), grid.tempos().len());
        let song = read_midi(&midi::to_bytes(&notes(), &grid, "la").unwrap());
        assert_eq!(song.tempos.len(), grid.tempos().len());
        assert_eq!(song.notes, notes());
    }
}

#[test]
fn midi_refuses_what_it_cannot_express() {
    let note = [TickNote::new(0, 480, 60)];
    assert!(matches!(
        midi::to_bytes(&[TickNote::new(0, 480, 128)], &grid(), "la"),
        Err(midi::MidiError::Tone(128))
    ));
    assert!(matches!(
        midi::to_bytes(&[TickNote::new(-10, 480, 60)], &grid(), "la"),
        Err(midi::MidiError::NegativeTime)
    ));
    let slow = Grid::constant(3.5).unwrap();
    assert!(matches!(
        midi::to_bytes(&note, &slow, "la"),
        Err(midi::MidiError::Tempo(_))
    ));
    let wide = Grid::new(120.0, 0.0, 256, vec![]).unwrap();
    assert!(matches!(
        midi::to_bytes(&note, &wide, "la"),
        Err(midi::MidiError::BeatsPerBar(256))
    ));
}
