"""Reading and writing audio."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

#: Sample rate used for every stem MeloKopi writes.
SAMPLE_RATE = 44100


class AudioError(RuntimeError):
    """The input could not be read as audio."""


def decode(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any file ffmpeg understands into float32 stereo.

    Returns an array of shape ``(2, samples)``. Mono input is duplicated to both channels.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioError(
            "ffmpeg was not found. Install it first, for example: sudo apt install ffmpeg"
        )
    # An absolute path can never be mistaken for an ffmpeg option.
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise AudioError(f"Input file not found: {path}")

    # ffmpeg lowers the level by 3 dB when it spreads mono over two channels, so mono is
    # decoded as mono and duplicated here. Anything wider is mixed down to stereo by ffmpeg.
    channels = 1 if _channel_count(path) == 1 else 2
    command = [
        ffmpeg, "-nostdin", "-v", "error",
        "-i", str(path),
        "-map", "0:a:0", "-vn",
        "-f", "f32le", "-acodec", "pcm_f32le",
        "-ac", str(channels), "-ar", str(sample_rate),
        "-",
    ]  # fmt: skip
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        lines = result.stderr.decode("utf-8", errors="replace").strip().splitlines()
        detail = lines[-1].strip() if lines else "unknown error"
        raise AudioError(f"ffmpeg could not decode {path.name}: {detail}")

    samples = np.frombuffer(result.stdout, dtype="<f4")
    if samples.size < channels:
        raise AudioError(f"{path.name} contains no audio")
    if channels == 1:
        return np.stack([samples, samples])
    return samples[: samples.size // 2 * 2].reshape(-1, 2).T.copy()


def _channel_count(path: Path) -> int | None:
    """Number of channels of the first audio stream, or None when it cannot be told."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None
    command = [
        ffprobe, "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=channels", "-of", "default=nw=1:nk=1",
        str(path),
    ]  # fmt: skip
    result = subprocess.run(command, capture_output=True, check=False)
    try:
        return int(result.stdout.decode("ascii", errors="replace").split()[0])
    except (IndexError, ValueError):
        return None


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Average the channels of a ``(channels, samples)`` array."""
    if audio.ndim == 1:
        return audio.astype(np.float32, copy=False)
    return audio.mean(axis=0, dtype=np.float32)


def normalize_level(mono: np.ndarray, target: float = 0.8) -> np.ndarray:
    """Bring a recording up or down to a level the note model was made for.

    The note model, and the silence detection in front of it, work with absolute levels: the
    same voice 24 dB quieter loses most of its notes. The loudest moments (99.9th percentile)
    are scaled to ``target``, without letting any sample exceed full scale. Silence stays
    silence.
    """
    magnitude = np.abs(mono)
    loud = float(np.percentile(magnitude, 99.9)) if magnitude.size else 0.0
    if loud < 1e-4:
        return mono
    gain = min(target / loud, 1.0 / float(magnitude.max()))
    return (mono * gain).astype(np.float32, copy=False)


def resample(mono: np.ndarray, rate_from: int, rate_to: int) -> np.ndarray:
    """Resample a mono signal. Returns the input unchanged when the rates match."""
    if rate_from == rate_to:
        return mono
    import soxr

    return soxr.resample(mono, rate_from, rate_to).astype(np.float32, copy=False)


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write a ``(channels, samples)`` or mono array as 16-bit PCM WAV."""
    data = audio.T if audio.ndim == 2 else audio
    sf.write(str(path), np.clip(data, -1.0, 1.0), sample_rate, subtype="PCM_16")


def duration_seconds(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    return audio.shape[-1] / sample_rate
