"""The steps around the exported ONNX models, written out with numpy.

Only the networks themselves are exported to ONNX. Everything PyTorch did around them has to
happen in MeloKopi's own code: the short-time Fourier transform in front of Demucs and its
inverse behind, cutting a song into segments and blending the results, the mel spectrogram
in front of Beat This! and the peak picking behind it.

This module is the specification of those steps. It is checked against the original Python
packages (``compare_reference.py``), and the Rust implementation follows it line by line.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

# --------------------------------------------------------------------------------------------
# Demucs (htdemucs)
# --------------------------------------------------------------------------------------------

DEMUCS_RATE = 44100
#: Samples per segment: the 7.8 seconds the model was trained on. The exported graph only
#: accepts this length.
DEMUCS_SEGMENT = 343980
DEMUCS_NFFT = 4096
DEMUCS_HOP = 1024
#: Share of a segment that overlaps the next one.
DEMUCS_OVERLAP = 0.25
#: How many of the model's sources each exported stem holds: vocals, and drums + bass + other.
DEMUCS_STEM_SOURCES = (1, 3)


def hann(size: int) -> np.ndarray:
    """Periodic Hann window, as ``torch.hann_window``."""
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(size) / size)


def demucs_spec(wave: np.ndarray) -> np.ndarray:
    """Spectrogram of a ``(channels, samples)`` signal, as ``HTDemucs._spec``.

    Returns complex ``(channels, 2048, frames)`` with ``frames = ceil(samples / 1024)``. The
    signal is padded so that frame ``t`` is centred on sample ``t * 1024 + 512``, and the
    highest frequency bin is dropped.
    """
    nfft, hop = DEMUCS_NFFT, DEMUCS_HOP
    length = wave.shape[-1]
    frames = math.ceil(length / hop)
    pad = hop // 2 * 3
    padded = np.pad(wave, ((0, 0), (pad, pad + frames * hop - length)), mode="reflect")
    # torch.stft(center=True) pads half a window on both sides, again by reflection.
    padded = np.pad(padded, ((0, 0), (nfft // 2, nfft // 2)), mode="reflect")
    window = hann(nfft)
    out = np.empty((wave.shape[0], nfft // 2, frames), dtype=np.complex64)
    for t in range(frames):
        start = (t + 2) * hop  # the first two frames lie in the padding and are not used
        block = padded[:, start : start + nfft] * window
        out[:, :, t] = (np.fft.rfft(block, axis=-1) / math.sqrt(nfft))[:, : nfft // 2]
    return out


def demucs_ispec(spec: np.ndarray, length: int) -> np.ndarray:
    """Inverse of :func:`demucs_spec`, as ``HTDemucs._ispec``: ``(..., 2048, frames)`` complex
    to ``(..., length)`` real."""
    nfft, hop = DEMUCS_NFFT, DEMUCS_HOP
    frames = spec.shape[-1]
    lead = spec.shape[:-2]
    # Put back the dropped frequency bin and the two unused frames on each side, as zeros.
    full = np.zeros((*lead, nfft // 2 + 1, frames + 4), dtype=np.complex128)
    full[..., : nfft // 2, 2 : 2 + frames] = spec
    window = hann(nfft)
    blocks = np.fft.irfft(full * math.sqrt(nfft), n=nfft, axis=-2) * window[:, None]

    total = nfft + hop * (frames + 3)
    signal = np.zeros((*lead, total))
    envelope = np.zeros(total)
    for t in range(frames + 4):
        signal[..., t * hop : t * hop + nfft] += blocks[..., t]
        envelope[t * hop : t * hop + nfft] += window**2
    pad = hop // 2 * 3
    first = nfft // 2 + pad  # half a window of centring, then the padding of demucs_spec
    return (signal[..., first : first + length] / envelope[first : first + length]).astype(
        np.float32
    )


def to_channels(spec: np.ndarray) -> np.ndarray:
    """Complex ``(channels, bins, frames)`` to real ``(2 * channels, bins, frames)``: real and
    imaginary part of each channel next to each other, as the model takes it."""
    stacked = np.stack([spec.real, spec.imag], axis=1)  # (channels, 2, bins, frames)
    return stacked.reshape(-1, *spec.shape[1:]).astype(np.float32)


def from_channels(real: np.ndarray) -> np.ndarray:
    """Inverse of :func:`to_channels` for ``(..., 2 * channels, bins, frames)``."""
    pairs = real.reshape(*real.shape[:-3], -1, 2, *real.shape[-2:])
    return pairs[..., 0, :, :] + 1j * pairs[..., 1, :, :]


def demucs_segment(run: Callable[[np.ndarray, np.ndarray], tuple], wave: np.ndarray) -> np.ndarray:
    """Separate one segment of exactly DEMUCS_SEGMENT samples.

    ``run(mix, mag)`` is the exported network. Returns ``(stems, channels, samples)``.
    """
    assert wave.shape == (2, DEMUCS_SEGMENT), wave.shape
    mag = to_channels(demucs_spec(wave))
    spec_out, wave_out = run(wave[None].astype(np.float32), mag[None])
    return demucs_ispec(from_channels(spec_out[0]), DEMUCS_SEGMENT) + wave_out[0]


def demucs_weight() -> np.ndarray:
    """Cross-fade weights of one segment: a triangle that peaks in the middle."""
    segment = DEMUCS_SEGMENT
    weight = np.concatenate(
        [np.arange(1, segment // 2 + 1), np.arange(segment - segment // 2, 0, -1)]
    ).astype(np.float32)
    return weight / weight.max()


def demucs_plan(length: int) -> list[tuple[int, int, int, int]]:
    """How a recording of ``length`` samples is cut into segments.

    One entry per segment: ``(offset, chunk, start, skip)``. The segment covers the samples
    ``offset`` to ``offset + chunk`` of the recording. The model is given the DEMUCS_SEGMENT
    samples from ``start`` on (``start`` may be negative and the window may reach past the
    end; there is silence outside the recording), and the segment's result begins ``skip``
    samples into the model's output.

    A segment shorter than the model's length (the last one, or a short song) is centred in
    the window, so the model also hears what lies beside it in the song.
    """
    segment = DEMUCS_SEGMENT
    stride = int((1 - DEMUCS_OVERLAP) * segment)
    plan = []
    for offset in range(0, length, stride):
        chunk = min(segment, length - offset)
        skip = (segment - chunk) // 2
        plan.append((offset, chunk, offset - skip, skip))
    return plan


def demucs_separate(
    run: Callable[[np.ndarray, np.ndarray], tuple],
    wave: np.ndarray,
    progress: Callable[[float], None] | None = None,
) -> np.ndarray:
    """Separate a whole ``(2, samples)`` recording at 44.1 kHz into ``(stems, 2, samples)``.

    Follows ``demucs.api.Separator.separate_tensor`` and ``demucs.apply.apply_model`` with
    ``shifts=0``: the song is cut into segments that overlap by a quarter, and where two
    segments overlap their results are cross-faded with triangular weights.

    Demucs' own default additionally shifts the song by a random amount of up to half a
    second before cutting it, so that the segment borders fall somewhere else on every run.
    MeloKopi leaves that out: the result is the same every time.
    """
    wave = np.asarray(wave, dtype=np.float32)
    length = wave.shape[-1]
    reference = wave.mean(axis=0)
    mean = float(reference.mean())
    std = float(reference.std(ddof=1)) + 1e-8
    mix = (wave - mean) / std

    segment = DEMUCS_SEGMENT
    weight = demucs_weight()
    out: np.ndarray | None = None
    weights = np.zeros(length, dtype=np.float32)
    plan = demucs_plan(length)
    for number, (offset, chunk, start, skip) in enumerate(plan):
        window = np.zeros((2, segment), dtype=np.float32)
        lo, hi = max(0, start), min(length, start + segment)
        window[:, lo - start : hi - start] = mix[:, lo:hi]
        stems = demucs_segment(run, window)
        if out is None:
            out = np.zeros((stems.shape[0], 2, length), dtype=np.float32)
        out[:, :, offset : offset + chunk] += weight[:chunk] * stems[:, :, skip : skip + chunk]
        weights[offset : offset + chunk] += weight[:chunk]
        if progress is not None:
            progress((number + 1) / len(plan))
    assert out is not None
    # Demucs adds the song's mean level back to each of its four stems. The accompaniment is
    # the sum of three of them, so it gets the mean three times, as it does when the stems
    # are added up after separation.
    means = mean * np.asarray(DEMUCS_STEM_SOURCES, dtype=np.float32)[:, None, None]
    return (out / weights) * std + means


# --------------------------------------------------------------------------------------------
# Beat This!
# --------------------------------------------------------------------------------------------

BEAT_RATE = 22050
BEAT_NFFT = 1024
BEAT_HOP = 441  # 50 frames per second
BEAT_MELS = 128
BEAT_FMIN = 30.0
BEAT_FMAX = 11000.0
BEAT_CHUNK = 1500
BEAT_BORDER = 6
BEAT_FPS = 50


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    """Slaney's mel scale: linear below 1 kHz, logarithmic above."""
    hz = np.asarray(hz, dtype=np.float64)
    mel = hz / (200.0 / 3)
    log_region = hz >= 1000.0
    log_step = math.log(6.4) / 27.0
    return np.where(log_region, 15.0 + np.log(np.maximum(hz, 1e-10) / 1000.0) / log_step, mel)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    hz = mel * (200.0 / 3)
    log_step = math.log(6.4) / 27.0
    return np.where(mel >= 15.0, 1000.0 * np.exp(log_step * (mel - 15.0)), hz)


def mel_filterbank() -> np.ndarray:
    """Triangular mel filters, ``(513, 128)``, as ``torchaudio.functional.melscale_fbanks``
    with ``mel_scale="slaney"`` and ``norm=None``."""
    freqs = np.linspace(0.0, BEAT_RATE // 2, BEAT_NFFT // 2 + 1)
    mel_points = np.linspace(_hz_to_mel(BEAT_FMIN), _hz_to_mel(BEAT_FMAX), BEAT_MELS + 2)
    points = _mel_to_hz(mel_points)
    widths = np.diff(points)
    slopes = points[None, :] - freqs[:, None]  # (513, 130)
    down = -slopes[:, :-2] / widths[:-1]
    up = slopes[:, 2:] / widths[1:]
    return np.maximum(0.0, np.minimum(down, up))


def log_mel(signal: np.ndarray) -> np.ndarray:
    """Log-mel spectrogram ``(frames, 128)`` of a mono signal at 22.05 kHz, as
    ``beat_this.preprocessing.LogMelSpect``."""
    nfft, hop = BEAT_NFFT, BEAT_HOP
    signal = np.asarray(signal, dtype=np.float32)
    padded = np.pad(signal, (nfft // 2, nfft // 2), mode="reflect")
    frames = 1 + signal.shape[0] // hop
    window = hann(nfft)
    filters = mel_filterbank()
    out = np.empty((frames, BEAT_MELS), dtype=np.float32)
    for t in range(frames):
        block = padded[t * hop : t * hop + nfft] * window
        # normalized="frame_length": the transform is divided by the square root of its size.
        magnitude = np.abs(np.fft.rfft(block)) / math.sqrt(nfft)
        out[t] = np.log1p(1000.0 * (magnitude @ filters))
    return out


def beat_plan(total: int) -> list[tuple[int, int, int, int, int]]:
    """How a spectrogram of ``total`` frames is cut into chunks for the model.

    One entry per chunk: ``(start, lo, hi, left, right)``. The chunk holds the frames ``lo``
    to ``hi``, with ``left`` and ``right`` frames of zeros added. ``start`` is the frame the
    chunk's first position stands for, which is negative for the first chunk. The model's
    answers for the first and last BEAT_BORDER positions of a chunk are not used.
    """
    chunk, border = BEAT_CHUNK, BEAT_BORDER
    starts = list(range(-border, total - border, chunk - 2 * border))
    if total > chunk - 2 * border:
        # Move the last chunk back so that it ends with the song instead of being short.
        starts[-1] = total - (chunk - border)
    plan = []
    for start in starts:
        lo, hi = max(start, 0), min(start + chunk, total)
        plan.append((start, lo, hi, max(0, -start), max(0, min(border, start + chunk - total))))
    return plan


def beat_logits(run: Callable[[np.ndarray], tuple], spect: np.ndarray) -> tuple:
    """Beat and downbeat logits per frame for a whole spectrogram, as
    ``beat_this.inference.split_predict_aggregate`` with ``overlap_mode="keep_first"``."""
    total = spect.shape[0]
    border = BEAT_BORDER
    beat = np.full(total, -1000.0, dtype=np.float32)
    downbeat = np.full(total, -1000.0, dtype=np.float32)
    # Later chunks first, so that where two overlap the earlier one has the last word.
    for start, lo, hi, left, right in reversed(beat_plan(total)):
        piece = np.pad(spect[lo:hi], ((left, right), (0, 0)))
        b, d = run(piece[None].astype(np.float32))
        b, d = b[0][border:-border], d[0][border:-border]
        beat[start + border : start + border + b.shape[0]] = b
        downbeat[start + border : start + border + d.shape[0]] = d
    return beat, downbeat


def _peaks(logits: np.ndarray) -> np.ndarray:
    """Frames that are the maximum within three frames to either side and above zero (a
    probability over one half). Of a run of adjacent peaks only the middle is kept."""
    total = logits.shape[0]
    padded = np.concatenate([np.full(3, -np.inf), logits, np.full(3, -np.inf)])
    neighbourhood = np.stack([padded[i : i + total] for i in range(7)]).max(axis=0)
    frames = np.nonzero((logits == neighbourhood) & (logits > 0))[0]
    return _deduplicate(frames)


def _deduplicate(frames: np.ndarray, width: int = 1) -> np.ndarray:
    """As ``beat_this.model.postprocessor.deduplicate_peaks``: peaks at most ``width`` frames
    apart are replaced by their running mean."""
    result: list[float] = []
    if frames.size == 0:
        return np.asarray(result)
    position = float(frames[0])
    count = 1
    for frame in frames[1:]:
        if frame - position <= width:
            count += 1
            position += (frame - position) / count
        else:
            result.append(position)
            position = float(frame)
            count = 1
    result.append(position)
    return np.asarray(result)


def beats_from_logits(beat: np.ndarray, downbeat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Beat and downbeat times in seconds, as the "minimal" post-processing of Beat This!."""
    beats = _peaks(beat) / BEAT_FPS
    downbeats = _peaks(downbeat) / BEAT_FPS
    if beats.size:
        # A downbeat is a beat: move each one onto the nearest beat.
        downbeats = np.asarray([beats[np.abs(beats - time).argmin()] for time in downbeats])
    return beats, np.unique(downbeats)
