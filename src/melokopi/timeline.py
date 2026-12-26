"""Mapping between seconds in the recording and ticks in the project.

OpenUtau, like MIDI, counts time in ticks: 480 per quarter note. To make the notes sit on the
editor's grid, MeloKopi lays a tempo grid over the recording, built from the detected beats, and
shifts the whole song so that bars start on bar lines. A song recorded to a click gets one
constant tempo. A song whose tempo wanders gets a tempo map that follows its beats bar by bar.

Notes and audio go through the same mapping, so they stay in sync however good or bad the
tempo estimate is. Only the position of the grid lines depends on it.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .game import RawNote

TICKS_PER_BEAT = 480

#: Lowest and highest note OpenUtau's piano roll shows (C1 to B7).
MIN_TONE = 24
MAX_TONE = 107

#: A constant tempo "fits" when detected beats stray less than this from its grid (RMS).
STEADY_LIMIT_MS = 50.0

#: Share of the detected beats that must sit on one steady grid for the tempo to count as steady
#: although no straight line fits them. Measured on recordings with a known tempo: steady songs
#: the tracker struggled with reach 0.86 to 1.0, a freely drifting one 0.49.
CONSENSUS_SHARE = 0.8


@dataclass(frozen=True)
class Grid:
    """A tempo grid laid over the recording."""

    bpm: float
    """Tempo at tick 0."""
    origin: float = 0.0
    """Time in seconds that falls on tick 0. Never positive, so the audio starts at tick >= 0."""
    beats_per_bar: int = 4
    changes: tuple[tuple[int, float], ...] = ()
    """Later tempo changes as ``(tick, bpm)``, in ascending tick order."""

    def __post_init__(self) -> None:
        # Plain Python numbers only: values computed with numpy end up in YAML and MIDI files.
        object.__setattr__(self, "bpm", float(self.bpm))
        object.__setattr__(self, "origin", float(self.origin))
        object.__setattr__(self, "beats_per_bar", int(self.beats_per_bar))
        object.__setattr__(
            self, "changes", tuple((int(tick), float(bpm)) for tick, bpm in self.changes)
        )
        last = 0
        for tick, bpm in self.changes:
            if tick <= last or bpm <= 0:
                raise ValueError("tempo changes must have ascending ticks and positive tempos")
            last = tick
        if self.bpm <= 0:
            raise ValueError("the tempo must be positive")

    @property
    def tempos(self) -> tuple[tuple[int, float], ...]:
        """Every tempo of the project as ``(tick, bpm)``, starting at tick 0."""
        return ((0, float(self.bpm)), *self.changes)

    @cached_property
    def _segments(self) -> tuple[list[int], list[float], list[float]]:
        """Per tempo segment: first tick, time of that tick in seconds, tempo."""
        ticks: list[int] = []
        starts: list[float] = []
        bpms: list[float] = []
        seconds = self.origin
        for tick, bpm in self.tempos:
            if ticks:
                seconds += (tick - ticks[-1]) / TICKS_PER_BEAT * 60.0 / bpms[-1]
            ticks.append(tick)
            starts.append(seconds)
            bpms.append(bpm)
        return ticks, starts, bpms

    def exact_tick(self, seconds: float) -> float:
        """Position of a time in the recording, in fractional ticks."""
        ticks, starts, bpms = self._segments
        i = max(0, bisect_right(starts, seconds) - 1)
        return ticks[i] + (seconds - starts[i]) * bpms[i] / 60.0 * TICKS_PER_BEAT

    def tick(self, seconds: float) -> int:
        """Tick nearest to a time in the recording."""
        return round(self.exact_tick(seconds))

    def seconds(self, tick: float) -> float:
        ticks, starts, bpms = self._segments
        i = max(0, bisect_right(ticks, tick) - 1)
        return starts[i] + (tick - ticks[i]) / TICKS_PER_BEAT * 60.0 / bpms[i]

    @property
    def audio_start_tick(self) -> int:
        """Tick at which the recording itself begins."""
        return self.tick(0.0)

    @property
    def ticks_per_bar(self) -> int:
        return self.beats_per_bar * TICKS_PER_BEAT

    @property
    def bpm_range(self) -> tuple[float, float]:
        """Slowest and fastest tempo in the project."""
        values = [bpm for _, bpm in self.tempos]
        return min(values), max(values)


@dataclass(frozen=True)
class GridFit:
    """A :class:`Grid` and how it relates to the detected beats."""

    grid: Grid
    beat_count: int
    residual_ms: float
    """RMS distance between the detected beats and the best constant-tempo grid."""
    steady: bool
    """Whether one constant tempo fits the beats."""
    follows_beats: bool = False
    """Whether the grid is a tempo map that follows the beats."""
    agreement: float | None = None
    """Share of the detected beats that lie on the grid, when the tempo had to be found by
    majority because the tracker lost its footing in places. None for an ordinary fit."""


def _clean_bpm(bpm: float) -> float:
    """Drop measurement noise: 127.994 becomes 128, 93.4871 becomes 93.49."""
    nearest = round(bpm)
    return float(nearest) if abs(bpm - nearest) < 0.02 else round(bpm, 2)


def _typical_period(times: np.ndarray) -> float:
    """The beat period the tracker reports for most of the song's duration.

    A plain median over the intervals would favour passages counted in double time, simply
    because they contain twice as many intervals per second.
    """
    intervals = np.sort(np.diff(times))
    covered = np.cumsum(intervals)
    return float(intervals[np.searchsorted(covered, covered[-1] / 2.0)])


def _same_octave(spacing: float, reference: float) -> float:
    """Undo double-time or half-time counting relative to ``reference``.

    A spacing close to a whole multiple or fraction of the reference is the same tempo counted
    differently and is scaled back. Anything else is a different tempo and is returned as is.
    """
    ratio = max(spacing, reference) / min(spacing, reference)
    factor = round(ratio)
    if factor < 2 or abs(ratio - factor) >= 0.12 * factor:
        return spacing
    return spacing / factor if spacing > reference else spacing * factor


def _number_beats(times: np.ndarray, period: float, adapt: bool) -> tuple[np.ndarray, np.ndarray]:
    """Give every detected beat its beat number.

    Beat trackers sometimes miss a beat, stumble, or report off-beats as well for a while. A
    detection counts as a beat when it lies within a quarter period of where a beat is expected.
    A gap of two periods advances the number by two; detections in between are dropped.

    With ``adapt`` the expected period follows the performance. It is read from the next few
    detections when they are evenly spaced, else from the last few, else left as it is, so a
    passage where the tracker stumbles cannot bend it. Evenly spaced detections that keep
    missing the expected beats mean the tracker has shifted, and the grid shifts with it.
    """
    intervals = np.diff(times)

    def even_spacing(first: int, last: int) -> float | None:
        """Median of ``intervals[first:last]`` if those are evenly spaced."""
        window = intervals[max(0, first) : last]
        if window.size < 4:
            return None
        spacing = float(np.median(window))
        return spacing if float(np.ptp(window)) < 0.2 * spacing else None

    kept = [float(times[0])]
    numbers = [0]
    missed = 0
    for i in range(1, times.size):  # detection i closes interval i - 1
        local = None
        if adapt:
            local = even_spacing(i - 1, i + 4) or even_spacing(i - 6, i - 1)
            if local is not None:
                period = _same_octave(local, period)
        gap = float(times[i]) - kept[-1]
        step = max(1, round(gap / period))
        on_grid = abs(gap / period - step) <= 0.25
        if not on_grid and not (local is not None and missed >= 3):
            missed += 1
            continue
        kept.append(float(times[i]))
        numbers.append(numbers[-1] + step)
        missed = 0
    return np.asarray(kept), np.asarray(numbers, dtype=np.int64)


def _constant_fit(
    kept: np.ndarray, index: np.ndarray, bpm: float | None
) -> tuple[float, float, float]:
    """The best single tempo for numbered beats: BPM, time of beat 0, RMS residual in ms."""
    if bpm is None:
        slope, intercept = np.polyfit(index, kept, 1)
        residual = kept - (intercept + slope * index)
        # Fit once more without the beats the tracker clearly misplaced.
        keep = np.abs(residual) <= max(0.05, 3.0 * float(np.median(np.abs(residual))))
        if 8 <= keep.sum() < kept.size:
            slope, _ = np.polyfit(index[keep], kept[keep], 1)
        bpm = _clean_bpm(60.0 / float(slope))
    period = 60.0 / bpm
    anchor = float(np.median(kept - period * index))
    residual = kept - (anchor + period * index)
    return float(bpm), anchor, float(np.sqrt(np.mean(residual**2)) * 1000.0)


def _consensus(times: np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray, float] | None:
    """The beats that agree on one steady grid, if most of them do.

    A tracker that slips by half a beat for a while, or stumbles through a passage it cannot
    follow, leaves beats that no straight line fits although the song never changes tempo.
    Every tempo within 8 % of ``period`` is scored by how many detections lie on its beat or
    half-beat lines. When the best one holds at least CONSENSUS_SHARE of them, the detections
    on its beat lines are returned with their beat numbers, and the share. Otherwise None.
    """
    best_share, best_unit, best_offset = 0.0, 0.0, 0.0
    for candidate in np.linspace(period / 1.08, period * 1.08, 1601):
        unit = candidate / 2.0  # half a beat
        tolerance = min(0.04, 0.12 * unit) / unit
        phase = np.sort((times / unit) % 1.0)
        wrapped = np.concatenate([phase, phase + 1.0])
        inside = np.searchsorted(wrapped, phase + 2.0 * tolerance, side="right")
        inside = inside - np.arange(phase.size)  # detections in the window starting at each one
        first = int(np.argmax(inside))
        share = float(inside[first]) / phase.size
        if share > best_share:
            best_share, best_unit = share, float(unit)
            best_offset = float((phase[first] + tolerance) % 1.0 * unit)
    if best_share < CONSENSUS_SHARE:
        return None

    line = np.round((times - best_offset) / best_unit).astype(np.int64)
    near = np.abs(times - (best_offset + line * best_unit)) <= min(0.04, 0.12 * best_unit)
    # Of the two interleaved sets of lines, the beats are the one the tracker chose more often.
    odd = int(np.count_nonzero(near & (line % 2 == 1)) > np.count_nonzero(near & (line % 2 == 0)))
    chosen = near & (line % 2 == odd)
    numbers, first_of_each = np.unique((line[chosen] - odd) // 2, return_index=True)
    if numbers.size < 8:
        return None
    return times[chosen][first_of_each], numbers - numbers[0], best_share


def fit_grid(
    beats: Sequence[float],
    downbeats: Sequence[float] = (),
    bpm: float | None = None,
    follow: bool | None = None,
) -> GridFit:
    """Lay a tempo grid over beat times given in seconds.

    ``bpm`` fixes one tempo for the whole song; only the position of the grid is fitted then.
    ``follow`` chooses between a tempo map that follows the beats (True) and one constant tempo
    (False). By default the constant tempo is used when it fits the beats and the tempo map
    when it does not.

    With fewer than eight beats there is nothing to fit, and the result is 120 BPM (or ``bpm``)
    starting at time zero.
    """
    if bpm is not None and follow:
        raise ValueError("a fixed bpm and a tempo map that follows the beats exclude each other")
    times = np.sort(np.asarray(beats, dtype=np.float64))
    fallback = GridFit(Grid(bpm=float(bpm or 120.0)), int(times.size), 0.0, steady=False)
    if times.size < 8:
        return fallback
    typical = 60.0 / bpm if bpm else _typical_period(times)
    kept, index = _number_beats(times, typical, adapt=bpm is None)
    if kept.size < 8:
        return fallback

    # The best single tempo, and how far the beats are from it.
    constant_bpm, anchor, residual_ms = _constant_fit(kept, index, bpm)
    steady = residual_ms < STEADY_LIMIT_MS
    agreement = None
    if bpm is None and not steady and follow is not True:
        # No straight line fits. Before concluding that the tempo moves, see whether most of
        # the beats agree on one tempo and the rest are the tracker's stumbles.
        agreed = _consensus(times, 60.0 / constant_bpm)
        if agreed is not None:
            kept, index, agreement = agreed
            constant_bpm, anchor, residual_ms = _constant_fit(kept, index, None)
            steady = residual_ms < STEADY_LIMIT_MS
    period = 60.0 / constant_bpm

    beats_per_bar, phase = _bar_phase(kept, index, np.asarray(downbeats, dtype=np.float64))
    if follow is None:
        follow = bpm is None and not steady

    if follow:
        # Beat number 0 is the first detected beat. Extend the opening tempo back to time zero.
        span = min(8, kept.size - 1)
        period = (kept[span] - kept[0]) / (index[span] - index[0])
        anchor = float(kept[0])
    # Beat number at or before time zero that starts a bar. Its time becomes tick 0.
    beat_at_zero = math.floor(-anchor / period + 1e-9)
    first_bar_beat = beat_at_zero - ((beat_at_zero - phase) % beats_per_bar)
    origin = min(0.0, anchor + period * first_bar_beat)

    if follow:
        tempos = _tempo_map(kept, index - first_bar_beat, origin, beats_per_bar)
        grid = Grid(tempos[0][1], origin, beats_per_bar, tuple(tempos[1:]))
    else:
        grid = Grid(constant_bpm, origin, beats_per_bar)
    return GridFit(
        grid, int(times.size), residual_ms, steady, follows_beats=bool(follow), agreement=agreement
    )


def _tempo_map(
    times: np.ndarray, numbers: np.ndarray, origin: float, beats_per_bar: int
) -> list[tuple[int, float]]:
    """Tempo changes that put the first beat of every bar exactly on its bar line.

    ``numbers`` count beats from tick 0, so beat ``n`` belongs at tick ``480 * n``.
    """
    typical = 60.0 / float(np.median(np.diff(times) / np.diff(numbers)))
    anchors = [
        (int(n) * TICKS_PER_BEAT, float(t))
        for n, t in zip(numbers, times, strict=True)
        if n % beats_per_bar == 0
    ]
    last = (int(numbers[-1]) * TICKS_PER_BEAT, float(times[-1]))
    if not anchors or anchors[-1] != last:
        anchors.append(last)  # fit the final, incomplete bar too

    tempos: list[tuple[int, float]] = []
    tick, seconds = 0, origin
    for next_tick, next_seconds in anchors:
        if next_tick <= tick or next_seconds - seconds < 1e-3:
            continue
        beats = (next_tick - tick) / TICKS_PER_BEAT
        bpm = beats * 60.0 / (next_seconds - seconds)
        # A tracker glitch must not produce an absurd bar; the next bar catches up.
        bpm = round(min(max(bpm, typical / 2.0), typical * 2.0), 3)
        if not tempos or tempos[-1][1] != bpm:
            tempos.append((tick, bpm))
        # Continue from where this tempo really puts the bar line, so rounding cannot add up.
        seconds += beats * 60.0 / bpm
        tick = next_tick
    return tempos or [(0, round(typical, 3))]


def _bar_phase(times: np.ndarray, index: np.ndarray, downbeats: np.ndarray) -> tuple[int, int]:
    """Beats per bar, and the beat number (modulo that) on which bars start.

    Falls back to 4/4 starting on the first beat when the downbeats do not agree on a meter.
    """
    if downbeats.size < 2:
        return 4, 0
    nearest = np.abs(times[:, None] - downbeats[None, :]).argmin(axis=0)
    numbers = index[nearest]
    gaps = [int(g) for g in np.diff(numbers) if 1 <= g <= 12]
    if not gaps:
        return 4, 0
    beats_per_bar, votes = Counter(gaps).most_common(1)[0]
    if beats_per_bar < 2 or votes < 0.6 * len(gaps):
        return 4, 0
    phase = Counter(int(n) % beats_per_bar for n in numbers).most_common(1)[0][0]
    return beats_per_bar, phase


@dataclass(frozen=True)
class TickNote:
    """A note on the project grid."""

    position: int
    duration: int
    tone: int

    @property
    def end(self) -> int:
        return self.position + self.duration


def _round_half_up(value: float) -> int:
    return math.floor(value + 0.5)


def to_tick_notes(
    notes: Iterable[RawNote],
    grid: Grid,
    quantize: int | None = None,
    transpose: int = 0,
) -> list[TickNote]:
    """Place transcribed notes on the grid.

    ``quantize`` snaps note starts and ends to a note value: 16 means sixteenth notes. Without
    it, the singer's timing is kept to the tick. Notes never overlap in the result.
    """
    step = 4 * TICKS_PER_BEAT // quantize if quantize else 1
    if step < 1:
        raise ValueError("quantize is too fine for a 480-tick quarter note")

    placed: list[TickNote] = []
    for note in sorted(notes, key=lambda n: n.start):
        start = grid.tick(note.start)
        end = grid.tick(note.end)
        if step > 1:
            start = round(start / step) * step
            end = max(round(end / step) * step, start + step)
        tone = min(MAX_TONE, max(MIN_TONE, _round_half_up(note.pitch) + transpose))
        start = max(0, start)
        if placed and start < placed[-1].end:
            previous = placed[-1]
            if start <= previous.position:
                # Snapped onto the same slot as the previous note: keep the earlier one.
                continue
            placed[-1] = TickNote(previous.position, start - previous.position, previous.tone)
        if end > start:
            placed.append(TickNote(start, end - start, tone))
    return placed


NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def tone_name(tone: int) -> str:
    """Scientific pitch name of a MIDI note number: 60 is C4."""
    return f"{NOTE_NAMES[tone % 12]}{tone // 12 - 1}"
