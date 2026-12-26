"""Cut a vocal recording into phrases at silences.

The silence detection follows ``slicer2.py`` from openvpi/audio-slicer, as shipped in
openvpi/GAME (both MIT licensed, see THIRD_PARTY_NOTICES.md), so that the note model sees
audio cut the same way as in its reference implementation. MeloKopi adds an upper bound on
phrase length for stems that never fall fully silent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Chunk:
    """A phrase cut out of a longer recording."""

    start: int
    """Index of the first sample in the source recording."""
    samples: np.ndarray
    forced: bool = False
    """True when the phrase begins at a forced cut instead of a silence."""


def _rms(samples: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    """Centered RMS envelope, one value per hop."""
    pad = frame_length // 2
    squared = np.square(np.pad(samples, (pad, pad)), dtype=np.float64)
    total = np.concatenate(([0.0], np.cumsum(squared)))
    starts = np.arange(0, squared.shape[0] - frame_length + 1, hop_length)
    power = (total[starts + frame_length] - total[starts]) / frame_length
    return np.sqrt(np.maximum(power, 0.0))


class Slicer:
    """Silence-based slicer.

    Durations are given in milliseconds. The defaults are the values GAME uses for note
    extraction.
    """

    def __init__(
        self,
        sample_rate: int,
        threshold_db: float = -40.0,
        min_length: int = 1000,
        min_interval: int = 200,
        hop_size: int = 20,
        max_sil_kept: int = 100,
        max_length: int = 30000,
    ) -> None:
        if not min_length >= min_interval >= hop_size:
            raise ValueError("min_length >= min_interval >= hop_size must hold")
        if not max_sil_kept >= hop_size:
            raise ValueError("max_sil_kept >= hop_size must hold")
        if max_length < 2 * min_length:
            raise ValueError("max_length must be at least twice min_length")
        interval_samples = sample_rate * min_interval / 1000
        self.sample_rate = sample_rate
        self.threshold = 10 ** (threshold_db / 20.0)
        self.hop_size = round(sample_rate * hop_size / 1000)
        self.win_size = min(round(interval_samples), 4 * self.hop_size)
        self.min_length = round(sample_rate * min_length / 1000 / self.hop_size)
        self.min_interval = round(interval_samples / self.hop_size)
        self.max_sil_kept = round(sample_rate * max_sil_kept / 1000 / self.hop_size)
        self.max_length = round(sample_rate * max_length / 1000 / self.hop_size)

    def slice(self, samples: np.ndarray) -> list[Chunk]:
        """Split a mono recording into phrases, in order."""
        if samples.ndim != 1:
            raise ValueError("the slicer expects a mono signal")
        total_samples = samples.shape[0]
        if total_samples == 0:
            return []
        rms = _rms(samples, self.win_size, self.hop_size)
        if (total_samples + self.hop_size - 1) // self.hop_size <= self.min_length:
            ranges = [(0, rms.shape[0])]
        else:
            ranges = self._silence_ranges(rms)

        chunks: list[Chunk] = []
        for begin, end in ranges:
            for sub_begin, sub_end, forced in self._limit_length(rms, begin, end):
                first = sub_begin * self.hop_size
                last = min(total_samples, sub_end * self.hop_size)
                if last > first:
                    chunks.append(Chunk(start=first, samples=samples[first:last], forced=forced))
        return chunks

    def _silence_ranges(self, rms: np.ndarray) -> list[tuple[int, int]]:
        """Frame ranges of the phrases that remain after removing long silences."""
        sil_tags: list[tuple[int, int]] = []
        silence_start: int | None = None
        clip_start = 0
        keep = self.max_sil_kept
        for i, level in enumerate(rms):
            if level < self.threshold:
                if silence_start is None:
                    silence_start = i
                continue
            if silence_start is None:
                continue
            is_leading_silence = silence_start == 0 and i > keep
            need_slice_middle = (
                i - silence_start >= self.min_interval and i - clip_start >= self.min_length
            )
            if not is_leading_silence and not need_slice_middle:
                silence_start = None
                continue
            if i - silence_start <= keep:
                pos = int(rms[silence_start : i + 1].argmin()) + silence_start
                sil_tags.append((0, pos) if silence_start == 0 else (pos, pos))
                clip_start = pos
            elif i - silence_start <= keep * 2:
                pos = int(rms[i - keep : silence_start + keep + 1].argmin()) + i - keep
                pos_l = int(rms[silence_start : silence_start + keep + 1].argmin()) + silence_start
                pos_r = int(rms[i - keep : i + 1].argmin()) + i - keep
                if silence_start == 0:
                    sil_tags.append((0, pos_r))
                    clip_start = pos_r
                else:
                    sil_tags.append((min(pos_l, pos), max(pos_r, pos)))
                    clip_start = max(pos_r, pos)
            else:
                pos_l = int(rms[silence_start : silence_start + keep + 1].argmin()) + silence_start
                pos_r = int(rms[i - keep : i + 1].argmin()) + i - keep
                sil_tags.append((0, pos_r) if silence_start == 0 else (pos_l, pos_r))
                clip_start = pos_r
            silence_start = None

        total_frames = rms.shape[0]
        if silence_start is not None and total_frames - silence_start >= self.min_interval:
            silence_end = min(total_frames, silence_start + keep)
            pos = int(rms[silence_start : silence_end + 1].argmin()) + silence_start
            sil_tags.append((pos, total_frames + 1))

        if not sil_tags:
            return [(0, total_frames)]
        ranges: list[tuple[int, int]] = []
        if sil_tags[0][0] > 0:
            ranges.append((0, sil_tags[0][0]))
        for (_, left), (right, _) in zip(sil_tags, sil_tags[1:], strict=False):
            ranges.append((left, right))
        if sil_tags[-1][1] < total_frames:
            ranges.append((sil_tags[-1][1], total_frames))
        return [(begin, end) for begin, end in ranges if end > begin]

    def _limit_length(self, rms: np.ndarray, begin: int, end: int) -> list[tuple[int, int, bool]]:
        """Cut a phrase longer than ``max_length`` at its quietest points."""
        pieces: list[tuple[int, int, bool]] = []
        forced = False
        while end - begin > self.max_length:
            # Look for the quietest frame in the second half of the allowed length.
            window_start = begin + self.max_length // 2
            window_end = min(begin + self.max_length, end - self.min_length)
            if window_end <= window_start:
                break
            cut = int(rms[window_start:window_end].argmin()) + window_start
            pieces.append((begin, cut, forced))
            begin = cut
            forced = True
        pieces.append((begin, end, forced))
        return pieces
