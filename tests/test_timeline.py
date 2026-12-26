import numpy as np
import pytest

from melokopi.game import RawNote
from melokopi.timeline import Grid, TickNote, fit_grid, to_tick_notes, tone_name


def make_beats(bpm, first, count, beats_per_bar=4, first_downbeat=0, jitter=0.0, seed=0):
    period = 60.0 / bpm
    beats = first + period * np.arange(count)
    if jitter:
        beats = beats + np.random.default_rng(seed).normal(0.0, jitter, count)
    return beats, beats[first_downbeat::beats_per_bar]


def test_fit_recovers_tempo_and_puts_downbeats_on_bar_lines():
    beats, downbeats = make_beats(128, first=0.37, count=400, first_downbeat=2, jitter=0.008)
    fit = fit_grid(beats, downbeats)

    assert fit.steady and not fit.follows_beats
    assert fit.grid.bpm == 128
    assert fit.grid.beats_per_bar == 4
    assert -4 * 60 / 128 < fit.grid.origin <= 0
    assert fit.grid.audio_start_tick >= 0
    # Every true downbeat lands within 15 ms of a bar line.
    true_downbeats = 0.37 + (60 / 128) * np.arange(2, 400, 4)
    ticks = np.array([fit.grid.tick(t) for t in true_downbeats])
    off_by = np.minimum(ticks % 1920, 1920 - ticks % 1920)
    assert off_by.max() <= 0.015 * 128 / 60 * 480


def test_fit_survives_missed_beats():
    beats, downbeats = make_beats(97.5, first=1.2, count=300)
    kept = np.delete(beats, [10, 11, 50, 120, 121, 122, 200])
    fit = fit_grid(kept, downbeats)
    assert fit.grid.bpm == pytest.approx(97.5, abs=0.01)
    assert fit.residual_ms < 5


def test_fit_detects_three_four_time():
    beats, downbeats = make_beats(90, first=0.1, count=120, beats_per_bar=3, first_downbeat=1)
    fit = fit_grid(beats, downbeats)
    assert fit.grid.beats_per_bar == 3
    assert fit.grid.ticks_per_bar == 1440
    assert fit.grid.tick(downbeats[5]) % 1440 == 0


def test_bpm_override_keeps_the_beat_phase():
    beats, downbeats = make_beats(70, first=0.25, count=100)
    fit = fit_grid(beats, downbeats, bpm=140)  # the user says it is double time
    assert fit.grid.bpm == 140
    # Detected beats fall on every second beat of the 140 BPM grid.
    assert all(fit.grid.tick(t) % 960 == 0 for t in beats[:20])


def drifting_beats(count=200, start_bpm=72.0, end_bpm=66.0, first=0.4):
    """Beats of a performance that slows down gradually."""
    periods = 60.0 / np.linspace(start_bpm, end_bpm, count - 1)
    return first + np.concatenate(([0.0], np.cumsum(periods)))


def test_wandering_tempo_gets_a_tempo_map_that_follows_the_beats():
    beats = drifting_beats()
    fit = fit_grid(beats, beats[::4])

    assert not fit.steady and fit.residual_ms > 50
    assert fit.follows_beats
    grid = fit.grid
    assert len(grid.tempos) > 20
    slowest, fastest = grid.bpm_range
    assert 65.5 < slowest < fastest < 72.5
    assert grid.origin <= 0 and grid.audio_start_tick >= 0
    # The first beat of every bar sits on its bar line, the others within a few ticks of a beat.
    assert all(abs(grid.exact_tick(t) % 1920) < 1 or abs(grid.exact_tick(t) % 1920 - 1920) < 1
               for t in beats[::4])  # fmt: skip
    off = np.array([grid.exact_tick(t) % 480 for t in beats])
    assert np.minimum(off, 480 - off).max() < 5


def test_tempo_map_is_a_consistent_two_way_mapping():
    grid = fit_grid(drifting_beats()).grid
    ticks = [grid.exact_tick(t) for t in np.linspace(0.0, 170.0, 500)]
    assert all(b > a for a, b in zip(ticks, ticks[1:], strict=False))  # time never runs backwards
    for seconds in (0.0, 3.21, 47.5, 120.0, 169.9):
        assert grid.seconds(grid.exact_tick(seconds)) == pytest.approx(seconds, abs=1e-9)


def test_extra_detections_between_beats_are_ignored():
    beats, downbeats = make_beats(70, first=0.42, count=150, jitter=0.01)
    # For 16 beats the tracker also reports the off-beats (double time).
    period = 60 / 70
    extra = beats[60:76] + period / 2
    fit = fit_grid(np.sort(np.concatenate([beats, extra])), downbeats)
    assert fit.steady
    assert fit.grid.bpm == pytest.approx(70, abs=0.05)


def test_irregular_tracker_glitches_do_not_bend_the_tempo_map():
    # Interval pattern taken from a real run: the tracker stumbles for about ten beats in an
    # otherwise even performance, splitting beats into uneven pieces.
    even = [0.86] * 60
    stumble = [0.58, 0.26, 0.3, 0.56, 0.58, 0.28, 0.84, 0.58, 0.28, 0.28, 0.56, 0.82, 0.3, 0.54]
    beats = 0.42 + np.concatenate(([0.0], np.cumsum(even + stumble + even)))
    fit = fit_grid(beats, follow=True)
    slowest, fastest = fit.grid.bpm_range
    # 0.86 s per beat is 69.8 BPM. The stumbled beats really come 0.82 to 0.86 s apart once
    # the pieces are put together, so that passage may read up to 72 BPM, but not 93 as it
    # does when every piece is counted as a beat.
    assert 68.5 < slowest <= fastest < 72.5


def test_sudden_tempo_change_is_followed():
    slow, _ = make_beats(90, first=0.5, count=48)
    fast, _ = make_beats(120, first=slow[-1] + 0.5, count=64)
    beats = np.concatenate([slow, fast])
    fit = fit_grid(beats)

    assert not fit.steady and fit.follows_beats
    tempos = [bpm for _, bpm in fit.grid.tempos]
    # 90 BPM, at most a bar or two that straddle the change, then 120 BPM.
    assert tempos[0] == pytest.approx(90, abs=0.5) and tempos[-1] == pytest.approx(120, abs=0.5)
    assert len(tempos) <= 4
    # Beats of both sections sit on the grid again once the map has caught up.
    off = np.array([fit.grid.exact_tick(t) % 480 for t in np.concatenate([slow[8:40], fast[16:]])])
    assert np.minimum(off, 480 - off).max() < 12


def test_double_time_detections_do_not_change_the_tempo():
    beats, downbeats = make_beats(100, first=0.3, count=120)
    off_beats = beats[40:80] + 0.3  # the tracker counts in double time for 40 beats
    fit = fit_grid(np.sort(np.concatenate([beats, off_beats])), downbeats)
    assert fit.steady and not fit.follows_beats
    assert fit.grid.bpm == 100


def test_tempo_map_can_be_forced_on_and_off():
    steady, downbeats = make_beats(120, first=0.3, count=64)
    followed = fit_grid(steady, downbeats, follow=True)
    assert followed.follows_beats
    assert followed.grid.bpm_range == pytest.approx((120, 120), abs=0.01)

    constant = fit_grid(drifting_beats(), follow=False)
    assert not constant.follows_beats and not constant.steady
    assert constant.grid.changes == ()
    assert 66 < constant.grid.bpm < 72

    with pytest.raises(ValueError):
        fit_grid(steady, bpm=120, follow=True)


def test_unclear_meter_defaults_to_four_four():
    beats, _ = make_beats(100, first=0.2, count=120)
    rng = np.random.default_rng(1)
    messy_downbeats = beats[np.sort(rng.choice(120, size=50, replace=False))]
    assert fit_grid(beats, messy_downbeats).grid.beats_per_bar == 4


def test_too_few_beats_falls_back_to_120():
    fit = fit_grid([0.5, 1.0, 1.5])
    assert fit.grid == Grid(bpm=120.0)
    assert not fit.steady and not fit.follows_beats
    assert fit_grid([], bpm=90).grid.bpm == 90


def test_grid_round_trip():
    grid = Grid(bpm=120, origin=-0.25)
    assert grid.tick(0.0) == 240
    assert grid.tick(0.25) == 480
    assert grid.seconds(480) == pytest.approx(0.25)


def test_grid_with_tempo_changes():
    # One bar at 120 BPM (2 s), then 60 BPM.
    grid = Grid(bpm=120, changes=((1920, 60.0),))
    assert grid.tempos == ((0, 120.0), (1920, 60.0))
    assert grid.tick(1.0) == 960
    assert grid.tick(2.0) == 1920
    assert grid.tick(3.0) == 2400  # one more second is only one beat now
    assert grid.seconds(2400) == pytest.approx(3.0)
    assert grid.bpm_range == (60.0, 120.0)
    with pytest.raises(ValueError):
        Grid(bpm=120, changes=((1920, 60.0), (960, 90.0)))


def test_notes_keep_singer_timing_by_default():
    grid = Grid(bpm=120)  # 960 ticks per second
    notes = to_tick_notes([RawNote(1.0, 1.51, 60.4), RawNote(1.51, 2.0, 61.5)], grid)
    assert notes == [TickNote(960, 490, 60), TickNote(1450, 470, 62)]


def test_quantize_snaps_and_never_overlaps():
    grid = Grid(bpm=120)
    raw = [
        RawNote(0.49, 0.74, 60),  # about a sixteenth late on beat 1
        RawNote(0.74, 0.76, 62),  # a blip that snaps onto the next slot
        RawNote(0.76, 1.30, 64),
    ]
    notes = to_tick_notes(raw, grid, quantize=16)
    assert all(n.position % 120 == 0 and n.duration % 120 == 0 for n in notes)
    assert all(a.end <= b.position for a, b in zip(notes, notes[1:], strict=False))
    assert all(n.duration > 0 for n in notes)
    assert notes[0] == TickNote(480, 240, 60)


def test_overlapping_input_is_trimmed():
    grid = Grid(bpm=120)
    notes = to_tick_notes([RawNote(0.0, 1.0, 60), RawNote(0.5, 1.5, 62)], grid)
    assert notes == [TickNote(0, 480, 60), TickNote(480, 960, 62)]


def test_transpose_and_range_clamp():
    grid = Grid(bpm=120)
    notes = to_tick_notes([RawNote(0, 1, 60), RawNote(1, 2, 120)], grid, transpose=-12)
    assert [n.tone for n in notes] == [48, 107]


def test_tone_name():
    assert tone_name(60) == "C4"
    assert tone_name(69) == "A4"
    assert tone_name(58) == "A#3"


def test_steady_song_stays_steady_when_the_tracker_slips_half_a_beat():
    # 120 BPM throughout. For a while the tracker reports the off-beats instead, then returns.
    beats = [1.0 + 0.5 * k for k in range(40)]
    beats += [1.0 + 0.5 * k + 0.25 for k in range(40, 60)]
    beats += [1.0 + 0.5 * k for k in range(60, 120)]
    fit = fit_grid(beats)
    assert fit.steady and not fit.follows_beats
    assert list(fit.grid.tempos) == [(0, 120.0)]
    assert fit.agreement == pytest.approx(1.0)
    # The beat lines are those of the larger group, not a compromise between the two.
    assert fit.grid.exact_tick(1.0) % 480 == pytest.approx(0.0, abs=1.0)


def test_steady_song_stays_steady_through_a_passage_the_tracker_cannot_follow():
    rng = np.random.default_rng(3)
    steady = [2.0 + 0.6 * k for k in range(150) if not 60 <= k < 75]  # 100 BPM
    lost = list(36.0 + 9.0 * np.sort(rng.random(13)))  # scattered guesses where it lost the beat
    fit = fit_grid(sorted(steady + lost))
    assert fit.steady and not fit.follows_beats
    assert fit.grid.bpm == pytest.approx(100.0, abs=0.05)
    assert fit.agreement is None or fit.agreement >= 0.8  # either way of getting there
    assert fit.grid.exact_tick(2.0) % 480 == pytest.approx(0.0, abs=5.0)


def test_drifting_tempo_is_not_mistaken_for_a_stumbling_tracker():
    # A real accelerando from 100 to 112 BPM: no single grid holds most of the beats.
    periods = np.linspace(0.6, 60 / 112, 160)
    beats = 1.0 + np.concatenate([[0.0], np.cumsum(periods)])
    fit = fit_grid(beats)
    assert fit.follows_beats and fit.agreement is None
    low, high = fit.grid.bpm_range
    assert low == pytest.approx(100.0, abs=1.5) and high == pytest.approx(112.0, abs=1.5)
