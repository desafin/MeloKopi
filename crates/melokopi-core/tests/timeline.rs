//! Laying the tempo grid and placing notes on it. Ported from `tests/test_timeline.py`.
//!
//! Where the Python tests draw from NumPy's random generator, the same numbers are read from
//! the fixture `timeline.json`, which stores the inputs of those tests under their names.

mod support;

use melokopi_core::RawNote;
use melokopi_core::timeline::{
    Grid, GridError, GridFit, TickNote, fit_grid, to_tick_notes, tone_name,
};
use serde::Deserialize;
use support::{close, cumsum, fixture, linspace};

/// Evenly spaced beats and the first beat of every bar.
fn make_beats(
    bpm: f64,
    first: f64,
    count: usize,
    beats_per_bar: usize,
    first_downbeat: usize,
) -> (Vec<f64>, Vec<f64>) {
    let period = 60.0 / bpm;
    let beats: Vec<f64> = (0..count).map(|k| first + period * k as f64).collect();
    let downbeats = beats
        .iter()
        .skip(first_downbeat)
        .step_by(beats_per_bar)
        .copied()
        .collect();
    (beats, downbeats)
}

/// Beats of a performance that slows down gradually.
fn drifting_beats() -> Vec<f64> {
    let periods: Vec<f64> = linspace(72.0, 66.0, 199)
        .iter()
        .map(|bpm| 60.0 / bpm)
        .collect();
    std::iter::once(0.0)
        .chain(cumsum(&periods))
        .map(|t| 0.4 + t)
        .collect()
}

fn every_fourth(beats: &[f64]) -> Vec<f64> {
    beats.iter().step_by(4).copied().collect()
}

fn sorted(mut values: Vec<f64>) -> Vec<f64> {
    values.sort_by(f64::total_cmp);
    values
}

fn fit(beats: &[f64], downbeats: &[f64]) -> GridFit {
    fit_grid(beats, downbeats, None, None).expect("the beats can be fitted")
}

/// Distance of each value from the nearest multiple of `unit`.
fn off_grid(values: impl IntoIterator<Item = f64>, unit: f64) -> f64 {
    values
        .into_iter()
        .map(|value| {
            let rest = value.rem_euclid(unit);
            rest.min(unit - rest)
        })
        .fold(0.0, f64::max)
}

/// Beats and downbeats of the Python test of that name, as NumPy's generator made them.
fn recorded(name: &str) -> (Vec<f64>, Vec<f64>) {
    #[derive(Deserialize)]
    struct Timeline {
        fits: Vec<Case>,
    }
    #[derive(Deserialize)]
    struct Case {
        name: String,
        beats: Vec<f64>,
        downbeats: Vec<f64>,
    }
    let timeline: Timeline = fixture("timeline.json");
    let case = timeline
        .fits
        .into_iter()
        .find(|case| case.name == name)
        .unwrap_or_else(|| panic!("the fixture has no case named {name:?}"));
    (case.beats, case.downbeats)
}

#[test]
fn fit_recovers_tempo_and_puts_downbeats_on_bar_lines() {
    // 128 BPM from 0.37 s, 8 ms of jitter, bars starting on the third beat.
    let (beats, downbeats) = recorded("test recovers tempo");
    assert_eq!(beats.len(), 400);
    let fit = fit(&beats, &downbeats);

    assert!(fit.steady && !fit.follows_beats);
    assert_eq!(fit.grid.bpm(), 128.0);
    assert_eq!(fit.grid.beats_per_bar(), 4);
    assert!(-4.0 * 60.0 / 128.0 < fit.grid.origin() && fit.grid.origin() <= 0.0);
    assert!(fit.grid.audio_start_tick() >= 0);
    // Every true downbeat lands within 15 ms of a bar line.
    let ticks = (2..400)
        .step_by(4)
        .map(|k| fit.grid.tick(0.37 + (60.0 / 128.0) * k as f64) as f64);
    assert!(off_grid(ticks, 1920.0) <= 0.015 * 128.0 / 60.0 * 480.0);
}

#[test]
fn fit_survives_missed_beats() {
    let (beats, downbeats) = make_beats(97.5, 1.2, 300, 4, 0);
    let kept: Vec<f64> = beats
        .iter()
        .enumerate()
        .filter(|(i, _)| ![10, 11, 50, 120, 121, 122, 200].contains(i))
        .map(|(_, &beat)| beat)
        .collect();
    let fit = fit(&kept, &downbeats);
    assert!(close(fit.grid.bpm(), 97.5, 0.01));
    assert!(fit.residual_ms < 5.0);
}

#[test]
fn fit_detects_three_four_time() {
    let (beats, downbeats) = make_beats(90.0, 0.1, 120, 3, 1);
    let fit = fit(&beats, &downbeats);
    assert_eq!(fit.grid.beats_per_bar(), 3);
    assert_eq!(fit.grid.ticks_per_bar(), 1440);
    assert_eq!(fit.grid.tick(downbeats[5]) % 1440, 0);
}

#[test]
fn bpm_override_keeps_the_beat_phase() {
    let (beats, downbeats) = make_beats(70.0, 0.25, 100, 4, 0);
    // The user says it is double time.
    let fit = fit_grid(&beats, &downbeats, Some(140.0), None).unwrap();
    assert_eq!(fit.grid.bpm(), 140.0);
    // Detected beats fall on every second beat of the 140 BPM grid.
    assert!(beats[..20].iter().all(|&t| fit.grid.tick(t) % 960 == 0));
}

#[test]
fn wandering_tempo_gets_a_tempo_map_that_follows_the_beats() {
    let beats = drifting_beats();
    let fit = fit(&beats, &every_fourth(&beats));

    assert!(!fit.steady && fit.residual_ms > 50.0);
    assert!(fit.follows_beats);
    let grid = &fit.grid;
    assert!(grid.tempos().len() > 20);
    let (slowest, fastest) = grid.bpm_range();
    assert!(65.5 < slowest && slowest < fastest && fastest < 72.5);
    assert!(grid.origin() <= 0.0 && grid.audio_start_tick() >= 0);
    // The first beat of every bar sits on its bar line, the others within a few ticks of a beat.
    assert!(
        off_grid(
            every_fourth(&beats).iter().map(|&t| grid.exact_tick(t)),
            1920.0
        ) < 1.0
    );
    assert!(off_grid(beats.iter().map(|&t| grid.exact_tick(t)), 480.0) < 5.0);
}

#[test]
fn tempo_map_is_a_consistent_two_way_mapping() {
    let grid = fit(&drifting_beats(), &[]).grid;
    let ticks: Vec<f64> = linspace(0.0, 170.0, 500)
        .iter()
        .map(|&t| grid.exact_tick(t))
        .collect();
    assert!(ticks.windows(2).all(|pair| pair[1] > pair[0])); // time never runs backwards
    for seconds in [0.0, 3.21, 47.5, 120.0, 169.9] {
        assert!(close(grid.seconds(grid.exact_tick(seconds)), seconds, 1e-9));
    }
}

#[test]
fn extra_detections_between_beats_are_ignored() {
    // 70 BPM with 10 ms of jitter. For 16 beats the tracker also reports the off-beats.
    let (beats, downbeats) = recorded("test extra detections");
    assert_eq!(beats.len(), 166);
    let fit = fit(&beats, &downbeats);
    assert!(fit.steady);
    assert!(close(fit.grid.bpm(), 70.0, 0.05));
}

#[test]
fn irregular_tracker_glitches_do_not_bend_the_tempo_map() {
    // Interval pattern taken from a real run: the tracker stumbles for about ten beats in an
    // otherwise even performance, splitting beats into uneven pieces.
    let even = [0.86; 60];
    let stumble = [
        0.58, 0.26, 0.3, 0.56, 0.58, 0.28, 0.84, 0.58, 0.28, 0.28, 0.56, 0.82, 0.3, 0.54,
    ];
    let intervals: Vec<f64> = even.iter().chain(&stumble).chain(&even).copied().collect();
    let beats: Vec<f64> = std::iter::once(0.0)
        .chain(cumsum(&intervals))
        .map(|t| 0.42 + t)
        .collect();
    let fit = fit_grid(&beats, &[], None, Some(true)).unwrap();
    let (slowest, fastest) = fit.grid.bpm_range();
    // 0.86 s per beat is 69.8 BPM. The stumbled beats really come 0.82 to 0.86 s apart once
    // the pieces are put together, so that passage may read up to 72 BPM, but not 93 as it
    // does when every piece is counted as a beat.
    assert!(68.5 < slowest && slowest <= fastest && fastest < 72.5);
}

#[test]
fn sudden_tempo_change_is_followed() {
    let (slow, _) = make_beats(90.0, 0.5, 48, 4, 0);
    let (fast, _) = make_beats(120.0, slow[47] + 0.5, 64, 4, 0);
    let beats: Vec<f64> = slow.iter().chain(&fast).copied().collect();
    let fit = fit(&beats, &[]);

    assert!(!fit.steady && fit.follows_beats);
    let tempos: Vec<f64> = fit.grid.tempos().iter().map(|&(_, bpm)| bpm).collect();
    // 90 BPM, at most a bar or two that straddle the change, then 120 BPM.
    assert!(close(tempos[0], 90.0, 0.5) && close(tempos[tempos.len() - 1], 120.0, 0.5));
    assert!(tempos.len() <= 4);
    // Beats of both sections sit on the grid again once the map has caught up.
    let settled = slow[8..40]
        .iter()
        .chain(&fast[16..])
        .map(|&t| fit.grid.exact_tick(t));
    assert!(off_grid(settled, 480.0) < 12.0);
}

#[test]
fn double_time_detections_do_not_change_the_tempo() {
    let (beats, downbeats) = make_beats(100.0, 0.3, 120, 4, 0);
    // The tracker counts in double time for 40 beats.
    let off_beats = beats[40..80].iter().map(|beat| beat + 0.3);
    let fit = fit(
        &sorted(beats.iter().copied().chain(off_beats).collect()),
        &downbeats,
    );
    assert!(fit.steady && !fit.follows_beats);
    assert_eq!(fit.grid.bpm(), 100.0);
}

#[test]
fn tempo_map_can_be_forced_on_and_off() {
    let (steady, downbeats) = make_beats(120.0, 0.3, 64, 4, 0);
    let followed = fit_grid(&steady, &downbeats, None, Some(true)).unwrap();
    assert!(followed.follows_beats);
    let (slowest, fastest) = followed.grid.bpm_range();
    assert!(close(slowest, 120.0, 0.01) && close(fastest, 120.0, 0.01));

    let constant = fit_grid(&drifting_beats(), &[], None, Some(false)).unwrap();
    assert!(!constant.follows_beats && !constant.steady);
    assert!(constant.grid.changes().is_empty());
    assert!(66.0 < constant.grid.bpm() && constant.grid.bpm() < 72.0);

    assert_eq!(
        fit_grid(&steady, &[], Some(120.0), Some(true)),
        Err(GridError::BpmWithFollow)
    );
}

#[test]
fn unclear_meter_defaults_to_four_four() {
    // 100 BPM, with 50 of the 120 beats picked at random as "downbeats".
    let (beats, messy_downbeats) = recorded("test messy downbeats");
    assert_eq!((beats.len(), messy_downbeats.len()), (120, 50));
    assert_eq!(fit(&beats, &messy_downbeats).grid.beats_per_bar(), 4);
}

#[test]
fn too_few_beats_falls_back_to_120() {
    let fit = fit(&[0.5, 1.0, 1.5], &[]);
    assert_eq!(fit.grid, Grid::constant(120.0).unwrap());
    assert!(!fit.steady && !fit.follows_beats);
    assert_eq!(
        fit_grid(&[], &[], Some(90.0), None).unwrap().grid.bpm(),
        90.0
    );
}

#[test]
fn grid_round_trip() {
    let grid = Grid::new(120.0, -0.25, 4, vec![]).unwrap();
    assert_eq!(grid.tick(0.0), 240);
    assert_eq!(grid.tick(0.25), 480);
    assert!(close(grid.seconds(480.0), 0.25, 1e-12));
}

#[test]
fn grid_with_tempo_changes() {
    // One bar at 120 BPM (2 s), then 60 BPM.
    let grid = Grid::new(120.0, 0.0, 4, vec![(1920, 60.0)]).unwrap();
    assert_eq!(grid.tempos(), [(0, 120.0), (1920, 60.0)]);
    assert_eq!(grid.tick(1.0), 960);
    assert_eq!(grid.tick(2.0), 1920);
    assert_eq!(grid.tick(3.0), 2400); // one more second is only one beat now
    assert!(close(grid.seconds(2400.0), 3.0, 1e-12));
    assert_eq!(grid.bpm_range(), (60.0, 120.0));
    assert_eq!(
        Grid::new(120.0, 0.0, 4, vec![(1920, 60.0), (960, 90.0)]),
        Err(GridError::TempoChanges)
    );
}

#[test]
fn grids_need_a_positive_tempo_and_a_beat_per_bar() {
    assert_eq!(Grid::constant(0.0), Err(GridError::Tempo));
    assert_eq!(Grid::constant(-90.0), Err(GridError::Tempo));
    assert_eq!(
        Grid::new(120.0, 0.0, 4, vec![(0, 100.0)]),
        Err(GridError::TempoChanges)
    );
    assert_eq!(
        Grid::new(120.0, 0.0, 4, vec![(480, 0.0)]),
        Err(GridError::TempoChanges)
    );
    assert_eq!(
        Grid::new(120.0, 0.0, 0, vec![]),
        Err(GridError::BeatsPerBar)
    );
    assert_eq!(fit_grid(&[], &[], Some(0.0), None), Err(GridError::Tempo));
    // Twelve detections at the same instant have no tempo.
    assert_eq!(
        fit_grid(&[2.0; 12], &[], None, None),
        Err(GridError::NoTempo)
    );
}

#[test]
fn notes_keep_singer_timing_by_default() {
    let grid = Grid::constant(120.0).unwrap(); // 960 ticks per second
    let raw = [RawNote::new(1.0, 1.51, 60.4), RawNote::new(1.51, 2.0, 61.5)];
    let notes = to_tick_notes(&raw, &grid, None, 0).unwrap();
    assert_eq!(
        notes,
        [TickNote::new(960, 490, 60), TickNote::new(1450, 470, 62)]
    );
}

#[test]
fn quantize_snaps_and_never_overlaps() {
    let grid = Grid::constant(120.0).unwrap();
    let raw = [
        RawNote::new(0.49, 0.74, 60.0), // about a sixteenth late on beat 1
        RawNote::new(0.74, 0.76, 62.0), // a blip that snaps onto the next slot
        RawNote::new(0.76, 1.30, 64.0),
    ];
    let notes = to_tick_notes(&raw, &grid, Some(16), 0).unwrap();
    assert!(
        notes
            .iter()
            .all(|n| n.position % 120 == 0 && n.duration % 120 == 0)
    );
    assert!(
        notes
            .windows(2)
            .all(|pair| pair[0].end() <= pair[1].position)
    );
    assert!(notes.iter().all(|n| n.duration > 0));
    assert_eq!(notes[0], TickNote::new(480, 240, 60));
}

#[test]
fn quantize_cannot_be_finer_than_a_tick() {
    let grid = Grid::constant(120.0).unwrap();
    let raw = [RawNote::new(0.0, 1.0, 60.0)];
    assert_eq!(
        to_tick_notes(&raw, &grid, Some(1921), 0),
        Err(GridError::QuantizeTooFine)
    );
    assert!(to_tick_notes(&raw, &grid, Some(1920), 0).is_ok());
}

#[test]
fn overlapping_input_is_trimmed() {
    let grid = Grid::constant(120.0).unwrap();
    let raw = [RawNote::new(0.0, 1.0, 60.0), RawNote::new(0.5, 1.5, 62.0)];
    let notes = to_tick_notes(&raw, &grid, None, 0).unwrap();
    assert_eq!(
        notes,
        [TickNote::new(0, 480, 60), TickNote::new(480, 960, 62)]
    );
}

#[test]
fn transpose_and_range_clamp() {
    let grid = Grid::constant(120.0).unwrap();
    let raw = [RawNote::new(0.0, 1.0, 60.0), RawNote::new(1.0, 2.0, 120.0)];
    let notes = to_tick_notes(&raw, &grid, None, -12).unwrap();
    assert_eq!(notes.iter().map(|n| n.tone).collect::<Vec<_>>(), [48, 107]);
}

#[test]
fn tone_names() {
    assert_eq!(tone_name(60), "C4");
    assert_eq!(tone_name(69), "A4");
    assert_eq!(tone_name(58), "A#3");
}

#[test]
fn steady_song_stays_steady_when_the_tracker_slips_half_a_beat() {
    // 120 BPM throughout. For a while the tracker reports the off-beats instead, then returns.
    let beats: Vec<f64> = (0..120)
        .map(|k| {
            let slipped = if (40..60).contains(&k) { 0.25 } else { 0.0 };
            1.0 + 0.5 * k as f64 + slipped
        })
        .collect();
    let fit = fit(&beats, &[]);
    assert!(fit.steady && !fit.follows_beats);
    assert_eq!(fit.grid.tempos(), [(0, 120.0)]);
    assert!(close(fit.agreement.expect("found by majority"), 1.0, 1e-6));
    // The beat lines are those of the larger group, not a compromise between the two.
    assert!(fit.grid.exact_tick(1.0).rem_euclid(480.0) <= 1.0);
}

#[test]
fn steady_song_stays_steady_through_a_passage_the_tracker_cannot_follow() {
    // 100 BPM from 2 s, with 15 beats replaced by 13 scattered guesses where it lost the beat.
    let (beats, _) = recorded("test lost passage");
    assert_eq!(beats.len(), 148);
    let fit = fit(&beats, &[]);
    assert!(fit.steady && !fit.follows_beats);
    assert!(close(fit.grid.bpm(), 100.0, 0.05));
    assert!(fit.agreement.is_none_or(|share| share >= 0.8)); // either way of getting there
    assert!(fit.grid.exact_tick(2.0).rem_euclid(480.0) <= 5.0);
}

#[test]
fn drifting_tempo_is_not_mistaken_for_a_stumbling_tracker() {
    // A real accelerando from 100 to 112 BPM: no single grid holds most of the beats.
    let periods = linspace(0.6, 60.0 / 112.0, 160);
    let beats: Vec<f64> = std::iter::once(0.0)
        .chain(cumsum(&periods))
        .map(|t| 1.0 + t)
        .collect();
    let fit = fit(&beats, &[]);
    assert!(fit.follows_beats && fit.agreement.is_none());
    let (low, high) = fit.grid.bpm_range();
    assert!(close(low, 100.0, 1.5) && close(high, 112.0, 1.5));
}
