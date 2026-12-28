"""Record what the Python reference computes, for the Rust port to be compared against.

Run from the repository root:

    uv run python tools/fixtures/make_fixtures.py

It writes JSON files to ``crates/melokopi-core/tests/fixtures``. Every file holds inputs and
the results the reference implementation (``src/melokopi``) gives for them. The tests of the
``melokopi-core`` crate feed the same inputs to the Rust code and expect the same results.

The script is deterministic: running it again rewrites the same files, unless the reference
or one of the libraries it uses (numpy, ruamel.yaml, mido) has changed its behaviour.

For a wider comparison than the files kept in the repository, write a larger set somewhere
else and point the tests at it:

    uv run python tools/fixtures/make_fixtures.py --seed 7 --rounds 20 --out /tmp/melokopi-fixtures
    MELOKOPI_FIXTURES=/tmp/melokopi-fixtures cargo test -p melokopi-core

``--rounds`` multiplies the number of randomly generated cases and ``--seed`` changes them.

Audio-like inputs are not stored. Both sides generate them from a seed with the same integer
arithmetic (``noise`` below, ``support::noise`` in the Rust tests), which keeps the files small
and the signals identical to the last bit.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from ruamel.yaml import YAML

from melokopi import midi, ustx
from melokopi.game import RawNote, _append_chunk_notes, drop_faint_notes
from melokopi.slicer import Chunk, Slicer
from melokopi.timeline import Grid, TickNote, fit_grid, to_tick_notes, tone_name

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "crates" / "melokopi-core" / "tests" / "fixtures"

#: Set from the command line: which random cases, and how many times the usual number.
SEED = 0
ROUNDS = 1


def seeded(stream: int) -> np.random.Generator:
    """The random generator of one part of the fixtures."""
    return np.random.default_rng(stream + 1000 * SEED)


def save(folder: Path, name: str, data) -> None:
    path = folder / name
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
    print(f"{path}: {len(text.encode('utf-8')) / 1024:.0f} KB")


def floats(values) -> list[float]:
    return [float(v) for v in values]


# --------------------------------------------------------------------------------------------
# Signals both sides can generate


def noise(seed: int, count: int) -> np.ndarray:
    """``count`` integers in -32768..32767 from a counter-based generator (SplitMix64)."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(count, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(48)).astype(np.int64) - 32768


def signal(seed: int, segments: list[list[int]]) -> np.ndarray:
    """White noise whose level changes from segment to segment.

    ``segments`` are ``[samples, level]`` pairs; level 1024 is full scale, 0 is silence.
    """
    level = np.repeat([s[1] for s in segments], [s[0] for s in segments]).astype(np.int64)
    exact = (noise(seed, level.size) * level).astype(np.float64) / float(1 << 25)
    return exact.astype(np.float32)


# --------------------------------------------------------------------------------------------
# Numbers


def numbers_fixture() -> dict:
    rng = seeded(101)
    rounds = []
    for digits in (0, 2, 3):
        values = [0.125, 0.375, 0.0625, 2.675, 2.5, 3.5, -2.5, 0.5, 1.5, 93.4871, 127.994]
        values += [1e-7, 123456.7895, 0.0005, 0.0015, 0.0025, -0.0004, 1e15 + 0.3, 1e17, 0.0]
        values += floats(rng.uniform(-300, 300, 60 * ROUNDS))
        values += floats(np.round(rng.uniform(0, 300, 40 * ROUNDS), 4))  # many decimal halves
        values += [k / 8 for k in range(-9, 10)] + [k / 16 for k in range(1, 16)]
        values += [k / 2000 for k in range(1, 40, 2)]
        rounds += [[v, digits, round(v, digits)] for v in values]

    reprs = [0.0, -0.0, 1.0, 128.0, 96.5, 0.1, 1e-4, 1e-5, 1.5e-7, 1e15, 1e16, 1.5e16, 9.999e15]
    reprs += [123456.789, 5e-324, 1.7976931348623157e308, 2.5e17, 0.30000000000000004, 1 / 3]
    reprs += floats(rng.uniform(-1000, 1000, 60 * ROUNDS))
    reprs += floats(10.0 ** rng.uniform(-30, 30, 80 * ROUNDS) * rng.choice([-1, 1], 80 * ROUNDS))
    reprs += floats(np.round(rng.uniform(20, 400, 40 * ROUNDS), 3))

    ints = [0.5, 1.5, 2.5, -0.5, -1.5, 3.4999999, 1e9 + 0.5, -7.5, 480.5, 481.5]
    ints += floats(rng.uniform(-5000, 5000, 60 * ROUNDS)) + [k + 0.5 for k in range(-20, 20)]

    sums = []
    for count in [*range(0, 40), 63, 64, 65, 127, 128, 129, 130, 255, 256, 257, 1000, 4097, 20001]:
        seed = 7 + count
        values = (noise(seed, count) * (np.arange(count) % 7 + 1)).astype(np.float64) / 32768.0
        entry = {"seed": seed, "count": count, "sum": float(np.sum(values))}
        if count:
            entry["mean"] = float(np.mean(values))
            entry["median"] = float(np.median(values))
        sums.append(entry)

    spaces = []
    spans = [(0.0, 1.0, 5), (0.4629, 0.54, 1601), (-3.0, 7.5, 12), (2.0, 2.0, 4)]
    spans += [(0.5 / 1.08, 0.5 * 1.08, 1601), (1.0, 2.0, 1), (5e-324, 1e-323, 4)]
    for start, stop, count in spans:
        values = np.linspace(start, stop, count)
        picks = sorted({0, 1, 2, count // 3, count // 2, count - 2, count - 1} & set(range(count)))
        spaces.append({"start": start, "stop": stop, "count": count,
                       "values": [[i, float(values[i])] for i in picks]})  # fmt: skip

    mods = [[a, b, float(np.float64(a) % b)] for a, b in
            [(2.75, 1.0), (-0.25, 1.0), (3.0, 1.0), (-3.0, 1.0), (0.0, 1.0), (1e-17, 1.0),
             (-1e-17, 1.0), (7.3, 2.5), (-7.3, 2.5), (123.456, 0.3)]]  # fmt: skip
    return {
        "round_digits": rounds,
        "repr": [[v, repr(v)] for v in reprs],
        "round_int": [[v, round(v)] for v in ints],
        "sums": sums,
        "linspace": spaces,
        "mod": mods,
    }


# --------------------------------------------------------------------------------------------
# Timeline


def grid_dict(grid: Grid) -> dict:
    return {
        "bpm": grid.bpm,
        "origin": grid.origin,
        "beats_per_bar": grid.beats_per_bar,
        "changes": [list(change) for change in grid.changes],
    }


def fit_case(name: str, beats, downbeats=(), bpm=None, follow=None) -> dict:
    beats, downbeats = floats(beats), floats(downbeats)
    case = {"name": name, "beats": beats, "downbeats": downbeats, "bpm": bpm, "follow": follow}
    try:
        fit = fit_grid(beats, downbeats, bpm=bpm, follow=follow)
    except (ValueError, ZeroDivisionError) as error:
        case["error"] = type(error).__name__
        return case
    grid = fit.grid
    last = max(beats, default=10.0)
    seconds = [-1.5, 0.0, 0.123, last / 3, last, last + 3.7, *beats[:1], *beats[-1:]]
    ticks = [0.0, 479.5, 12345.25, grid.exact_tick(last) + 100.0, -250.0]
    slowest, fastest = grid.bpm_range
    case["fit"] = {
        "grid": grid_dict(grid),
        "beat_count": fit.beat_count,
        "residual_ms": fit.residual_ms,
        "steady": fit.steady,
        "follows_beats": fit.follows_beats,
        "agreement": fit.agreement,
        "audio_start_tick": grid.audio_start_tick,
        "ticks_per_bar": grid.ticks_per_bar,
        "bpm_range": [slowest, fastest],
        "ticks": [[s, grid.exact_tick(s), grid.tick(s)] for s in seconds],
        "seconds": [[t, grid.seconds(t)] for t in ticks],
    }
    return case


def make_beats(bpm, first, count, beats_per_bar=4, first_downbeat=0, jitter=0.0, seed=0):
    """The helper of tests/test_timeline.py."""
    period = 60.0 / bpm
    beats = first + period * np.arange(count)
    if jitter:
        beats = beats + np.random.default_rng(seed).normal(0.0, jitter, count)
    return beats, beats[first_downbeat::beats_per_bar]


def drifting_beats(count=200, start_bpm=72.0, end_bpm=66.0, first=0.4):
    periods = 60.0 / np.linspace(start_bpm, end_bpm, count - 1)
    return first + np.concatenate(([0.0], np.cumsum(periods)))


def test_inputs() -> dict:
    """Inputs of the Python tests that come out of numpy's random generator."""
    recovers, recovers_down = make_beats(128, first=0.37, count=400, first_downbeat=2, jitter=0.008)
    extra, extra_down = make_beats(70, first=0.42, count=150, jitter=0.01)
    plain, _ = make_beats(100, first=0.2, count=120)
    messy = plain[np.sort(np.random.default_rng(1).choice(120, size=50, replace=False))]
    lost = 36.0 + 9.0 * np.sort(np.random.default_rng(3).random(13))
    return {
        "recovers_tempo": {"beats": floats(recovers), "downbeats": floats(recovers_down)},
        "extra_detections": {"beats": floats(extra), "downbeats": floats(extra_down)},
        "messy_downbeats": floats(messy),
        "lost_passage": floats(lost),
    }


def timeline_fixture() -> dict:
    rng = seeded(202)
    fits = []

    def add(name, beats, downbeats=(), **options):
        fits.append(fit_case(name, beats, downbeats, **options))

    # The scenarios of the Python tests.
    inputs = test_inputs()
    add("test recovers tempo", **inputs["recovers_tempo"])
    beats, downbeats = make_beats(97.5, first=1.2, count=300)
    add("test missed beats", np.delete(beats, [10, 11, 50, 120, 121, 122, 200]), downbeats)
    add("test three four", *make_beats(90, first=0.1, count=120, beats_per_bar=3, first_downbeat=1))
    add("test bpm override", *make_beats(70, first=0.25, count=100), bpm=140)
    add("test wandering", drifting_beats(), drifting_beats()[::4])
    add("test tempo map two way", drifting_beats())
    beats, downbeats = (
        floats(inputs["extra_detections"]["beats"]),
        inputs["extra_detections"]["downbeats"],
    )
    extra = np.asarray(beats[60:76]) + (60 / 70) / 2
    add("test extra detections", np.sort(np.concatenate([beats, extra])), downbeats)
    even = [0.86] * 60
    stumble = [0.58, 0.26, 0.3, 0.56, 0.58, 0.28, 0.84, 0.58, 0.28, 0.28, 0.56, 0.82, 0.3, 0.54]
    add(
        "test glitches",
        0.42 + np.concatenate(([0.0], np.cumsum(even + stumble + even))),
        follow=True,
    )
    slow, _ = make_beats(90, first=0.5, count=48)
    fast, _ = make_beats(120, first=slow[-1] + 0.5, count=64)
    add("test sudden change", np.concatenate([slow, fast]))
    beats, downbeats = make_beats(100, first=0.3, count=120)
    add("test double time", np.sort(np.concatenate([beats, beats[40:80] + 0.3])), downbeats)
    steady, downbeats = make_beats(120, first=0.3, count=64)
    add("test forced on", steady, downbeats, follow=True)
    add("test forced off", drifting_beats(), follow=False)
    add("test bpm with follow", steady, bpm=120, follow=True)
    add("test messy downbeats", make_beats(100, first=0.2, count=120)[0], inputs["messy_downbeats"])
    add("test too few", [0.5, 1.0, 1.5])
    add("test none with bpm", [], bpm=90)
    slipped = [1.0 + 0.5 * k for k in range(40)]
    slipped += [1.0 + 0.5 * k + 0.25 for k in range(40, 60)]
    slipped += [1.0 + 0.5 * k for k in range(60, 120)]
    add("test slips half a beat", slipped)
    held = [2.0 + 0.6 * k for k in range(150) if not 60 <= k < 75]
    add("test lost passage", sorted(held + inputs["lost_passage"]))
    add(
        "test accelerando",
        1.0 + np.concatenate([[0.0], np.cumsum(np.linspace(0.6, 60 / 112, 160))]),
    )

    # Seeded variations. Beat times are rounded to the microsecond to keep the file small.
    def performance(count, bpm, first, jitter=0.0, frames=False):
        beats = first + 60.0 / bpm * np.arange(count) + rng.normal(0.0, jitter, count)
        beats = np.sort(beats)
        # A beat tracker reports frame times: multiples of 20 ms.
        return np.round(beats * 50) / 50 if frames else np.round(beats, 6)

    def bars(beats, per_bar, phase, keep=1.0):
        downbeats = beats[phase::per_bar]
        return downbeats[rng.random(downbeats.size) < keep]

    for i in range(10 * ROUNDS):
        count = int(rng.integers(24, 140))
        beats = performance(
            count, rng.uniform(55, 190), rng.uniform(0, 2), rng.uniform(0, 0.012), i % 2 == 0
        )
        per_bar = int(rng.choice([2, 3, 4, 4, 4, 5, 6, 7]))
        add(f"steady {i}", beats, bars(beats, per_bar, int(rng.integers(0, per_bar)), 0.9))
    for i in range(6 * ROUNDS):
        beats = performance(
            int(rng.integers(60, 140)), rng.uniform(60, 170), rng.uniform(0, 1), 0.006, i % 2 == 0
        )
        gone = rng.choice(beats.size, size=int(rng.integers(3, 14)), replace=False)
        add(f"missed {i}", np.delete(beats, gone), bars(beats, 4, int(rng.integers(0, 4))))
    for i in range(6 * ROUNDS):
        bpm = rng.uniform(60, 130)
        beats = performance(int(rng.integers(80, 140)), bpm, rng.uniform(0, 1), 0.004, i % 2 == 0)
        a = int(rng.integers(10, 40))
        b = a + int(rng.integers(8, 30))
        off = np.round(beats[a:b] + 30.0 / bpm, 6)
        add(f"double time {i}", np.sort(np.concatenate([beats, off])), bars(beats, 4, 0))
    for i in range(8 * ROUNDS):
        count = int(rng.integers(50, 140))
        periods = 60.0 / np.linspace(rng.uniform(60, 140), rng.uniform(60, 140), count - 1)
        beats = np.round(rng.uniform(0, 1.5) + np.concatenate(([0.0], np.cumsum(periods))), 6)
        follow = [None, None, True, False][i % 4]
        add(f"drifting {i}", beats, bars(beats, int(rng.choice([3, 4])), 0), follow=follow)
    for i in range(4 * ROUNDS):
        a = performance(int(rng.integers(24, 60)), rng.uniform(70, 110), rng.uniform(0, 1), 0.003)
        b = performance(
            int(rng.integers(24, 60)), rng.uniform(115, 170), a[-1] + rng.uniform(0.3, 0.7), 0.003
        )
        add(f"sudden change {i}", np.concatenate([a, b]), follow=[None, True, False, None][i % 4])
    for i in range(8 * ROUNDS):
        bpm = float(np.round(rng.uniform(60, 160), 1))
        beats = performance(int(rng.integers(30, 110)), bpm, rng.uniform(0, 1), 0.006, i % 2 == 0)
        told = [bpm, 2 * bpm, bpm / 2, bpm * 1.03, bpm + 0.37, 97.0, 3 * bpm, bpm][i % 8]
        add(f"bpm override {i}", beats, bars(beats, 4, int(rng.integers(0, 4))), bpm=told,
            follow=[None, False][i % 2])  # fmt: skip
    for i in range(6 * ROUNDS):
        beats = performance(
            int(rng.integers(40, 120)), rng.uniform(70, 150), rng.uniform(0, 1), 0.005
        )
        downbeats = rng.permutation(rng.choice(beats, size=int(rng.integers(2, 30)), replace=False))
        downbeats = np.round(downbeats + rng.normal(0, 0.02, downbeats.size), 6)
        add(f"messy downbeats {i}", beats, downbeats, follow=[None, True, False][i % 3])
    for count in range(0, 11):
        beats = performance(count, 100.0, 0.3, 0.004)
        add(f"few beats {count}", beats, beats[::4], bpm=[None, 100.0][count % 2])
    for i in range(8 * ROUNDS):
        bpm = rng.uniform(80, 150)
        period = 60.0 / bpm
        count = int(rng.integers(80, 150))
        beats = rng.uniform(0, 1) + period * np.arange(count)
        a = int(rng.integers(15, 40))
        b = a + int(rng.integers(8, 25))
        if i % 2 == 0:
            beats[a:b] += period / 2  # the tracker reports the off-beats for a while
        else:
            lost = beats[a] + (beats[b] - beats[a]) * np.sort(rng.random(b - a))
            beats = np.concatenate([beats[:a], lost, beats[b:]])  # scattered guesses
        beats = np.round(np.sort(beats + rng.normal(0, 0.003, beats.size)), 6)
        add(f"stumbling tracker {i}", beats, follow=[None, None, False, None][i % 4])
    for i in range(4 * ROUNDS):
        beats = np.round(np.sort(rng.uniform(0, 60, int(rng.integers(10, 80)))), 6)
        add(f"no tempo {i}", beats, beats[::5])
    add("repeated times", [1.0, 1.0, 1.5, 1.5, 2.0, 2.0, 2.5, 2.5, 3.0, 3.0, 3.5, 3.5, 4.0, 4.0])
    add("all at once", [2.0] * 12)
    add("unsorted", [4.0, 0.5, 3.5, 1.0, 3.0, 1.5, 2.5, 2.0, 4.5, 5.0, 5.5, 6.0], [2.5, 0.5, 4.5])
    add("late start", 95.0 + 0.5 * np.arange(40), 95.0 + 2.0 * np.arange(10))

    # Notes on the grid.
    grids = [
        Grid(bpm=120),
        Grid(bpm=128.0, origin=-0.5, beats_per_bar=4),
        Grid(bpm=93.49, origin=-1.2345, beats_per_bar=3),
        Grid(bpm=100.0, changes=((1920, 96.5), (3840, 104.25))),
        fit_grid(drifting_beats(80), drifting_beats(80)[::4]).grid,
    ]
    placements = []
    for i in range(36 * ROUNDS):
        grid = grids[i % len(grids)]
        count = int(rng.integers(0, 40))
        starts = np.round(np.sort(rng.uniform(0, 30, count)), 6)
        lengths = np.round(rng.uniform(0.02, 1.2, count), 6)
        if i % 3 == 0:  # the model's notes follow each other without gaps or overlaps
            ends = np.append(starts[1:], starts[-1:] + 0.5) if count else starts
        else:
            ends = starts + lengths
        pitches = np.round(rng.uniform(30, 100, count), 3)
        if i % 4 == 1:
            pitches = np.round(pitches * 2) / 2  # many notes exactly between two keys
        if i % 5 == 2:
            starts, ends = (
                np.round(starts * 1920) / 1920,
                np.round(ends * 1920) / 1920,
            )  # half ticks
        notes = [
            RawNote(float(s), float(e), float(p))
            for s, e, p in zip(starts, ends, pitches, strict=True)
        ]
        if i % 6 == 3:
            notes = [notes[j] for j in rng.permutation(count)]
        quantize = [None, 16, 8, 32, 4, 64, None, 16, 0, 3, 1920, 48][i % 12]
        transpose = int(rng.choice([0, 0, 12, -12, 7, -30, 40]))
        placements.append(placement_case(grid, notes, quantize, transpose))
    placements.append(placement_case(grids[0], [RawNote(0.0, 1.0, 60.0)], 1921, 0))
    early = [RawNote(-2.0, -1.0, 60.0), RawNote(-1.0, 0.2, 61.0)]
    early += [RawNote(0.2, 0.2, 62.0), RawNote(0.3, 0.25, 63.0)]
    placements.append(placement_case(grids[1], early, None, 0))

    return {
        "fits": fits,
        "placements": placements,
        "tone_names": [
            [tone, tone_name(tone)]
            for tone in [0, 11, 12, 21, 24, 58, 60, 69, 107, 108, 127, -1, -13]
        ],
    }


def placement_case(grid: Grid, notes: list[RawNote], quantize, transpose: int) -> dict:
    case = {
        "grid": grid_dict(grid),
        "notes": [[n.start, n.end, n.pitch] for n in notes],
        "quantize": quantize,
        "transpose": transpose,
    }
    try:
        placed = to_tick_notes(notes, grid, quantize, transpose)
    except ValueError as error:
        case["error"] = type(error).__name__
    else:
        case["placed"] = [[n.position, n.duration, n.tone] for n in placed]
    return case


# --------------------------------------------------------------------------------------------
# Slicer and notes


def slicer_case(name, rate, seed, segments, **options) -> dict:
    """``segments`` are ``[seconds, level]`` pairs."""
    segments = [[int(round(seconds * rate)), level] for seconds, level in segments]
    chunks = Slicer(rate, **options).slice(signal(seed, segments))
    return {
        "name": name,
        "sample_rate": rate,
        "seed": seed,
        "segments": segments,
        "options": options,
        "chunks": [[c.start, int(c.samples.shape[0]), c.forced] for c in chunks],
    }


def slicer_fixture() -> list:
    rng = seeded(303)
    loud, soft, hush = 300, 60, 4  # level 10 is the -40 dB threshold: 10 / 1024 / sqrt(3) = 0.0056
    cases = [
        slicer_case(
            "phrases",
            16000,
            1,
            [[0.8, 0], [2.0, loud], [1.0, 0], [3.0, loud], [0.6, 0], [1.5, soft], [1.0, 0]],
        ),  # fmt: skip
        slicer_case("short recording", 16000, 2, [[0.6, loud]]),
        slicer_case("just over a second", 16000, 3, [[0.5, loud], [0.3, 0], [0.5, loud]]),
        slicer_case("all silence", 16000, 4, [[5.0, 0]]),
        slicer_case("no silence", 8000, 5, [[50.0, loud]]),
        slicer_case("dip", 8000, 6, [[22.0, loud], [0.3, 20], [27.7, loud]]),
        slicer_case("forced cuts", 8000, 7, [[47.0, loud]], max_length=10000),
        slicer_case("leading silence", 16000, 8, [[3.0, 0], [2.0, loud]]),
        slicer_case(
            "short leading silence", 16000, 9, [[0.05, 0], [2.0, loud], [0.4, 0], [2.0, loud]]
        ),
        slicer_case("trailing silence", 16000, 10, [[2.0, loud], [3.0, 0]]),
        slicer_case(
            "short pauses",
            16000,
            11,
            [[1.5, loud], [0.15, 0], [1.5, loud], [0.25, 0], [1.5, loud], [0.12, 0], [0.4, loud]],
        ),  # fmt: skip
        slicer_case(
            "quiet hum between",
            16000,
            12,
            [[2.0, loud], [0.5, hush], [2.0, loud], [0.21, hush], [2.0, soft], [1.3, hush]],
        ),  # fmt: skip
        slicer_case(
            "near the threshold",
            16000,
            13,
            [[2.0, loud], [0.6, 17], [2.0, loud], [0.6, 18], [2.0, loud], [0.6, 16], [1.0, loud]],
        ),  # fmt: skip
        slicer_case(
            "cd rate", 44100, 14, [[0.3, 0], [1.7, loud], [0.45, hush], [2.2, soft], [0.9, 0]]
        ),
        slicer_case(
            "custom options",
            16000,
            15,
            [[1.0, loud], [0.3, 0], [0.7, loud], [0.3, 0], [3.0, loud]],
            threshold_db=-30.0,
            min_length=500,
            min_interval=100,
            hop_size=10,
            max_sil_kept=50,
            max_length=2000,
        ),  # fmt: skip
        slicer_case(
            "odd window",
            11025,
            16,
            [[1.2, loud], [0.4, 0], [2.0, loud]],
            min_interval=22,
            hop_size=7,
            max_sil_kept=30,
        ),  # fmt: skip
        slicer_case("one sample", 16000, 17, [[1 / 16000, loud]]),
        slicer_case(
            "long and broken",
            8000,
            18,
            [[40.0, loud], [0.25, 0], [35.0, soft], [2.0, 0], [31.0, loud]],
        ),  # fmt: skip
    ]
    for i in range(12 * ROUNDS):
        rate = int(rng.choice([8000, 16000, 22050]))
        segments = []
        for _ in range(int(rng.integers(3, 14))):
            if rng.random() < 0.45:
                seconds = float(np.round(rng.choice([0.05, 0.15, 0.22, 0.3, 0.5, 1.0, 2.5]), 3))
                segments.append([seconds, int(rng.choice([0, 0, hush, 12]))])
            else:
                segments.append(
                    [float(np.round(rng.uniform(0.2, 12.0), 3)), int(rng.choice([loud, soft, 30]))]
                )
        options = {"max_length": int(rng.choice([4000, 10000]))} if i % 3 == 0 else {}
        cases.append(slicer_case(f"random {i}", rate, 100 + i, segments, **options))
    return cases


def notes_fixture() -> dict:
    rng = seeded(404)
    faint = []
    rate = 8000
    for i in range(14 * ROUNDS):
        segments = []
        for _ in range(int(rng.integers(3, 9))):
            segments.append(
                [
                    int(rng.integers(rate // 2, rate * 4)),
                    int(rng.choice([300, 300, 120, 40, 12, 3, 0])),
                ]
            )
        mono = signal(500 + i, segments)
        length = mono.size / rate
        count = int(rng.integers(4, 40)) if i != 3 else 14
        starts = np.sort(rng.uniform(0, length * (1.1 if i % 4 == 0 else 0.98), count))
        ends = starts + rng.uniform(0.01, 0.9, count)
        notes = [
            RawNote(float(s), float(e), 60.0 + j)
            for j, (s, e) in enumerate(zip(starts, ends, strict=True))
        ]
        if i == 3:
            notes[2] = RawNote(notes[2].end, notes[2].start, 61.0)  # ends before it starts
            notes[5] = RawNote(-0.4, 0.2, 62.0)  # starts before the recording
        kept, dropped = drop_faint_notes(notes, mono, rate)
        faint.append({
            "sample_rate": rate,
            "seed": 500 + i,
            "segments": segments,
            "notes": [[n.start, n.end, n.pitch] for n in notes],
            "kept": [notes.index(n) for n in kept],
            "dropped": dropped,
        })  # fmt: skip

    phrases = []
    for _ in range(16 * ROUNDS):
        rate = int(rng.choice([44100, 16000]))
        notes: list[RawNote] = []
        calls = []
        position = 0
        previous_length = 0.0
        for _ in range(int(rng.integers(1, 8))):
            forced = bool(rng.random() < 0.5)
            position += (
                int(round(previous_length * rate)) if forced else int(rng.integers(0, rate * 3))
            )
            position = max(0, position)  # a phrase cannot begin before the recording
            result = []
            for k in range(int(rng.integers(0, 6))):
                duration = float(
                    np.float32(rng.choice([0.0, 0.11, 0.25, 0.5, 1.0]) + rng.uniform(0, 0.4))
                )
                pitch = float(np.float32(rng.choice([60.0, 60.5, 61.5, 59.5, 64.2, 60.49])))
                voiced = bool(rng.random() < (0.9 if k == 0 else 0.7))
                if rng.random() < 0.08:
                    duration = float(rng.choice([0.0, -0.1]))
                result.append([duration, pitch, voiced])
            _append_chunk_notes(notes, Chunk(position, np.zeros(1, np.float32), forced),
                                [tuple(r) for r in result], rate)  # fmt: skip
            calls.append({"start": position, "forced": forced, "result": result})
            previous_length = sum(r[0] for r in result)
        phrases.append({
            "sample_rate": rate,
            "calls": calls,
            "notes": [[n.start, n.end, n.pitch] for n in notes],
        })  # fmt: skip
    return {"faint": faint, "phrases": phrases}


# --------------------------------------------------------------------------------------------
# Files


COMMENT = "Generated for the tests"

#: Expected texts longer than this are stored as their length and hash.
INLINE_LIMIT = 3000


def repeated(repeat: str, length: int, tail: str = "") -> dict:
    """A long text, written down as the recipe for it: ``repeat`` over and over, cut to
    ``length`` characters, then ``tail``."""
    return {"repeat": repeat, "length": length, "tail": tail}


def expand(text) -> str:
    if isinstance(text, dict):
        repeat = text["repeat"]
        return (repeat * (text["length"] // len(repeat) + 1))[: text["length"]] + text["tail"]
    return text


def fnv1a(data: bytes) -> str:
    """64-bit FNV-1a hash, as 16 hex digits."""
    value = 0xCBF29CE484222325
    for byte in data:
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def reads_back(project: ustx.Project, text: str) -> bool:
    """Whether a YAML reader gets the project's free text back out of the file.

    It does not always: ruamel.yaml, which the reference writes with, wraps text longer than
    the line width, and when the break falls right after an escaped character such as a tab,
    it leaves out the backslash that keeps the break from being read as a space.
    """
    doc = YAML(typ="safe").load(text)
    waves = project.wave_tracks
    return (
        doc["name"] == project.name
        and doc["comment"] == project.comment
        and all(note["lyric"] == project.lyric for note in doc["voice_parts"][0]["notes"])
        and [t["track_name"] for t in doc["tracks"]] == ["Vocal", *(w.name for w in waves)]
        and [w["relative_path"] for w in doc["wave_parts"]] == [w.relative_path for w in waves]
        and [w["name"] for w in doc["wave_parts"]] == [Path(w.relative_path).name for w in waves]
    )


def ustx_case(name, grid, notes, lyric="la", waves=(), comment=COMMENT) -> dict:
    """``name``, ``lyric``, ``comment`` and the texts in ``waves`` (``[name, path, ms, muted]``)
    may be recipes made by ``repeated``."""
    tracks = [ustx.WaveTrack(expand(w[0]), expand(w[1]), w[2], w[3]) for w in waves]
    project = ustx.Project(expand(name), grid, notes, expand(lyric), tracks, expand(comment))
    text = ustx.dumps(project)
    case = {
        "name": name,
        "comment": comment,
        "grid": grid_dict(grid),
        "notes": [[n.position, n.duration, n.tone] for n in notes],
        "lyric": lyric,
        "waves": [list(w) for w in waves],
        "reads_back": reads_back(project, text),
    }
    if len(text) <= INLINE_LIMIT:
        case["text"] = text
    else:
        case["length"] = len(text.encode("utf-8"))
        case["hash"] = fnv1a(text.encode("utf-8"))
    return case


def midi_case(grid, notes, lyric="la") -> dict:
    case = {
        "grid": grid_dict(grid),
        "notes": [[n.position, n.duration, n.tone] for n in notes],
        "lyric": lyric,
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "melody.mid"
        try:
            midi.write(path, notes, grid, lyric)
        except ValueError as error:
            case["error"] = type(error).__name__
        else:
            case["hex"] = path.read_bytes().hex()
    return case


#: Text that YAML could misread, or that cannot be written as it is.
AWKWARD = [
    "+", "no", "null", "1", "a: b", "- x", "'", '"', "\\", "라", " ", "  two  spaces  ",
    "tab\there", "line\nbreak", "\r\n", "\x00\x01\x07\x08\x0b\x0c\x1b\x1f\x7f",
    "\x80\x85\x9f\xa0\xa1",
    "\u2028\u2029\ufeff\ufffd\ufffe\uffff", "\ue000\ud7ff", "😀🎵\U0010ffff", "e\u0301", "שלום",
    "{a: 1}", "[x]", "~", "@", "`", "%", "!tag", "&a", "*a", "? x", "| ", "> ", "#", "yes",
    'Song: "quoted" #1 - [live]', "back\\slash and \"quotes\" and 'single'", "",
]  # fmt: skip


def outputs_fixture() -> dict:
    rng = seeded(505)
    grid = Grid(bpm=128.0, origin=-0.5, beats_per_bar=4)
    notes = [TickNote(1920, 240, 64), TickNote(2160, 480, 66), TickNote(4000, 100, 59)]
    waves = [
        ["Instrumental", "instrumental.wav", 200_000.0, False],
        ["Original vocal (reference)", "vocals.wav", 200_000.0, True],
    ]
    rubato = Grid(bpm=100.0, changes=((1920, 96.5), (3840, 104.25)))
    followed = fit_grid(drifting_beats(60), drifting_beats(60)[::4]).grid
    many = []
    tick = 0
    for _ in range(40):
        tick += int(rng.integers(0, 600))
        length = int(rng.integers(1, 900))
        many.append(TickNote(tick, length, int(rng.integers(24, 108))))
        tick += length

    projects = [
        ustx_case("My Song", grid, notes, "ら", waves),
        ustx_case("Empty", Grid(bpm=120.0, beats_per_bar=3), []),
        ustx_case("Rubato", rubato, notes),
        ustx_case("노래", grid, notes, "라"),
        ustx_case("Followed", followed, many, "la", waves[:1]),
        ustx_case("Defaults", Grid(bpm=120), notes[:1], comment="Generated by MeloKopi 0.1.0"),
        ustx_case("", grid, notes[:1], "", comment=""),
        ustx_case(
            "Bars", Grid(bpm=93.49, origin=-1.2345, beats_per_bar=7), [TickNote(0, 3360, 24)]
        ),
        ustx_case(
            "Exactly a bar",
            Grid(bpm=60.0, beats_per_bar=1),
            [TickNote(0, 480, 107), TickNote(480, 1, 60)],
        ),
        ustx_case("Before zero", grid, [TickNote(-4000, 100, 60), TickNote(-3000, 500, 61)]),
        ustx_case(
            "Folders",
            grid,
            notes[:1],
            "la",
            [
                ['Band: "live"', "stems/band track.wav", 123456.78949, False],
                ["탬버린", "오디오/탬버린.wav", 0.0004, True],
                ["", "a/b/", 0.0005, False],
                ["x", ".", 2.5, False],
                ["y", "", 1e15 + 0.3, False],
                ["z", "../up.wav", 1e17, False],
                ["w", "x/./y.wav", -0.0004, False],
                ["v", "..", 0.0015, False],
                ["u", "/abs//p.wav", 59.99949999, False],
            ],
        ),  # fmt: skip
        # Every awkward text once as a track name and as a file name in a folder.
        ustx_case(
            AWKWARD[-3],
            grid,
            notes[:1],
            AWKWARD[-2],
            [[text, f"stems/{text}", 1000.0 * i, i % 2 == 1] for i, text in enumerate(AWKWARD)],
            comment=AWKWARD[13],
        ),  # fmt: skip
    ]
    for i, lyric in enumerate(AWKWARD):
        if i % 6 == 0:
            projects.append(ustx_case(AWKWARD[(i + 7) % len(AWKWARD)], grid, notes[:1], lyric))
    for bpm in [20.0, 59.94, 123.457, 399.99, 1e-05, 0.0001, 1234567.125, 1e16, 2.5e17, 7.0]:
        projects.append(ustx_case(f"Tempo {bpm!r}", Grid(bpm=bpm), notes[:1]))

    # Text so long that the writer wraps it (the line width is 4096 columns).
    long_texts = [
        repeated("lorem ipsum dolor sit amet consectetur ", 4300),
        repeated("x", 4090, " tail of the line " + "y" * 30),
        repeated("y", 4200),
        repeated("ab ", 4150, "\"q\" 's' end  of  it"),
        repeated("word  ", 4200),
        repeated('"', 2200),
        repeated("é" * 60 + " ", 4270),
        repeated("a b\n", 4200),
        repeated("가나다 ", 4160),
        repeated("\\ ", 4120),
        repeated("one two 'three' four \"five\" six  seven\teight ", 9000),
        repeated("a  b ", 4200),
        repeated("ab\ncd ef\n gh ", 4300),
    ]
    for text in long_texts:
        projects.append(ustx_case(text, grid, notes[:1]))
        projects.append(ustx_case("Long lyric", grid, notes[:2], text))
        projects.append(ustx_case("Long track", grid, notes[:1], "la", [[text, text, 10.0, False]]))
    projects.append(ustx_case("Long comment", grid, [], "la", comment=long_texts[0]))
    # The exact column at which a line is broken, for every place free text goes.
    for width in range(4066, 4102):
        text = repeated("abcdefg ", width, "tail end")
        folder = repeated("abcdefg ", width - 5, "/d/tail end")
        projects.append(
            ustx_case(text, grid, notes[:1], text, [[text, folder, 10.0, False]], comment=text)
        )

    # Every way a phrase with an escaped character (the tab) can fall on the line break.
    phrase = "one two 'three' four \"five\" six  seven\teight "
    for shift in range(len(phrase)):
        text = repeated(phrase[shift:] + phrase[:shift], 4200)
        projects.append(ustx_case(text, grid, [], "la", [["Band", text, 10.0, False]]))

    # Random text and numbers, for whatever the cases above did not think of.
    alphabet = list("abcdefghij  \"'\\\n\t:-#{}[],&*!|>%@`")
    alphabet += [
        "é",
        "가",
        "ら",
        "😀",
        "\x00",
        "\x7f",
        "\x85",
        "\xa0",
        "\u2028",
        "\ufeff",
        "\ufffe",
    ]

    def random_text(most: int) -> str:
        return "".join(rng.choice(alphabet, size=int(rng.integers(0, most))))

    def random_grid() -> Grid:
        ticks = np.cumsum(rng.integers(1, 5000, int(rng.integers(0, 6))))
        changes = tuple(
            (int(t), float(np.round(rng.uniform(20, 400), int(rng.integers(0, 4))))) for t in ticks
        )
        bpm = float(rng.choice([rng.uniform(20, 400), np.round(rng.uniform(20, 400), 2)]))
        return Grid(bpm, -float(rng.uniform(0, 3)), int(rng.integers(1, 13)), changes)

    def random_notes(most: int) -> list[TickNote]:
        def one() -> TickNote:
            position, duration = int(rng.integers(0, 100_000)), int(rng.integers(1, 3000))
            return TickNote(position, duration, int(rng.integers(0, 128)))

        return [one() for _ in range(int(rng.integers(0, most)))]

    for i in range(8 * ROUNDS):
        if i % 4 == 3:  # long enough to be wrapped
            unit = random_text(40) or "x "
            texts = [
                repeated(unit, int(rng.integers(4000, 9000)), random_text(20)) for _ in range(5)
            ]
        else:
            texts = [random_text(120) for _ in range(5)]
        duration = float(
            rng.choice(
                [rng.uniform(0, 1e6), np.round(rng.uniform(0, 1e6), 3), rng.uniform(0, 1e-2)]
            )
        )
        any_grid, any_notes = random_grid(), random_notes(6)
        any_waves = [[texts[2], texts[3], duration, bool(rng.random() < 0.5)]]
        projects.append(
            ustx_case(texts[0], any_grid, any_notes, texts[1], any_waves, comment=texts[4])
        )

    midis = [
        midi_case(grid, notes),
        midi_case(rubato, notes),
        midi_case(rubato, notes[:2], "라"),
        midi_case(followed, many, "la"),
        midi_case(Grid(bpm=120), []),
        midi_case(Grid(bpm=120), notes, ""),
        midi_case(Grid(bpm=120), notes, "a rather long lyric " * 12),
        midi_case(Grid(bpm=120), notes, "긴 가사 " * 40),
        # Notes that overlap, touch, or have no length.
        midi_case(Grid(bpm=120), [TickNote(0, 100, 60), TickNote(50, 50, 62)]),
        midi_case(
            Grid(bpm=120), [TickNote(0, 100, 60), TickNote(0, 100, 64), TickNote(0, 200, 67)]
        ),
        midi_case(
            Grid(bpm=120), [TickNote(480, 0, 60), TickNote(480, 480, 60), TickNote(960, 480, 60)]
        ),
        midi_case(Grid(bpm=120), [TickNote(960, 480, 62), TickNote(0, 480, 60)]),
        midi_case(Grid(bpm=120), [TickNote(100, -50, 60)]),
        midi_case(
            Grid(bpm=120),
            [
                TickNote(0, 127, 0),
                TickNote(128, 16383, 127),
                TickNote(16384 * 3, 2097152, 1),
                TickNote(5_000_000, 300_000_000, 2),
            ],
        ),  # fmt: skip
        midi_case(Grid(bpm=100.0, changes=((480, 60.0), (960, 200.0))), [TickNote(480, 480, 60)]),
        midi_case(Grid(bpm=120), [TickNote(0, 480, 128)]),
        midi_case(Grid(bpm=120), [TickNote(-10, 480, 60)]),
    ]
    for beats_per_bar in [1, 2, 3, 5, 7, 12, 255, 256]:
        midis.append(midi_case(Grid(bpm=90.0, beats_per_bar=beats_per_bar), notes[:1]))
    for bpm in [3.5, 3.5762788, 3.6, 20.0, 59.94, 93.49, 123.457, 400.0, 1000.0, 1e9, 2.5e17]:
        midis.append(midi_case(Grid(bpm=bpm), notes[:1]))
    for _ in range(6 * ROUNDS):
        midis.append(midi_case(random_grid(), random_notes(40), random_text(60)))
    return {"ustx": projects, "midi": midis}


def main() -> None:
    global SEED, ROUNDS
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=OUT, help="folder to write to (default: %(default)s)"
    )
    parser.add_argument("--seed", type=int, default=0, help="which random cases to generate")
    parser.add_argument(
        "--rounds", type=int, default=1, help="how many times the usual number of them"
    )
    args = parser.parse_args()
    SEED, ROUNDS = args.seed, args.rounds

    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out, "numbers.json", numbers_fixture())
    save(args.out, "timeline.json", timeline_fixture())
    save(args.out, "slicer.json", slicer_fixture())
    save(args.out, "notes.json", notes_fixture())
    save(args.out, "outputs.json", outputs_fixture())


if __name__ == "__main__":
    main()
