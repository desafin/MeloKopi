"""Note transcription with GAME (Generative Adaptive MIDI Extractor) ONNX models.

The pipeline follows GAME's ONNX.md and the reference integration in OpenUtau
(``OpenUtau.Core/Analysis/GameOnnxBackend.cs``):

    encoder -> segmenter (D3PM sampling loop) -> bd2dur -> estimator
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .slicer import Chunk, Slicer

log = logging.getLogger(__name__)

#: Languages MeloKopi accepts that the GAME models have no dedicated id for.
UNIVERSAL_LANGUAGE_ID = 0


@dataclass(frozen=True)
class RawNote:
    """A sung note as the model heard it."""

    start: float
    """Onset in seconds from the start of the recording."""
    end: float
    pitch: float
    """MIDI note number. Fractional values mean the note was sung off the equal-tempered pitch."""


#: A note this much quieter than the song's typical note is accompaniment that leaked into the
#: separated vocal, not singing. In 1368 sung notes checked across 11 recordings the quietest
#: was 17 dB below the median note; a leaked bass note was 25 dB below.
FAINT_DB = 20.0


def drop_faint_notes(
    notes: list[RawNote], mono: np.ndarray, sample_rate: int
) -> tuple[list[RawNote], int]:
    """Remove notes that are far quieter than the rest. Returns the notes kept and the number
    dropped.

    Where the singer rests, a separated vocal still holds a faint remainder of the instruments,
    and the note model sometimes hears a note in it.
    """
    if len(notes) < 8:
        return notes, 0
    levels = np.empty(len(notes))
    for i, note in enumerate(notes):
        first = int(note.start * sample_rate)
        last = max(first + 1, int(note.end * sample_rate))
        segment = mono[first:last].astype(np.float64)
        levels[i] = 10.0 * np.log10(float(np.mean(segment**2)) + 1e-12) if segment.size else -120.0
    limit = float(np.median(levels)) - FAINT_DB
    kept = [note for note, level in zip(notes, levels, strict=True) if level >= limit]
    return kept, len(notes) - len(kept)


class GameError(RuntimeError):
    """The note model could not be loaded or run."""


def _make_sessions(model_dir: Path, device: str):
    """Load the four ONNX graphs and report which device they run on."""
    import onnxruntime as ort

    # ONNX Runtime prints long library-loading errors by itself when the GPU cannot be used.
    # MeloKopi reports that case in one line below; the details show up with --verbose.
    verbose = log.isEnabledFor(logging.DEBUG)
    ort.set_default_logger_severity(2 if verbose else 4)
    options = ort.SessionOptions()
    options.log_severity_level = 2 if verbose else 4

    def load(providers: list[str]) -> dict[str, ort.InferenceSession]:
        return {
            name: ort.InferenceSession(
                str(model_dir / f"{name}.onnx"), sess_options=options, providers=providers
            )
            for name in ("encoder", "segmenter", "estimator", "bd2dur")
        }

    if device in ("auto", "cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            # Makes the CUDA and cuDNN libraries installed alongside PyTorch visible.
            ort.preload_dlls()
        except Exception as error:  # noqa: BLE001 - optional step, CPU still works
            log.debug("onnxruntime.preload_dlls failed: %s", error)
        try:
            sessions = load(["CUDAExecutionProvider", "CPUExecutionProvider"])
            if all("CUDAExecutionProvider" in s.get_providers() for s in sessions.values()):
                return sessions, "cuda"
        except Exception as error:  # noqa: BLE001 - reported below, then CPU is tried
            log.debug("Creating CUDA sessions failed: %s", error)
        if device == "cuda":
            raise GameError(
                "The note model could not be started on the GPU. Run with --device cpu, or check "
                "that the NVIDIA driver and CUDA libraries are installed."
            )
        log.warning("GPU not usable for the note model, falling back to CPU.")
    elif device == "cuda":
        raise GameError("This onnxruntime build has no CUDA support. Run with --device cpu.")
    return load(["CPUExecutionProvider"]), "cpu"


class GameTranscriber:
    """Turns a solo vocal recording into notes."""

    def __init__(self, model_dir: str | Path, device: str = "auto") -> None:
        self.model_dir = Path(model_dir)
        config_path = self.model_dir / "config.json"
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise GameError(f"Cannot read {config_path}: {error}") from error
        self.sample_rate: int = int(config.get("samplerate", 44100))
        self.timestep: float = float(config.get("timestep", 0.01))
        self.languages: dict[str, int] = dict(config.get("languages") or {})
        self.loop: bool = bool(config.get("loop", True))
        self._sessions, self.device = _make_sessions(self.model_dir, device)
        self._inputs = {
            name: {i.name for i in session.get_inputs()} for name, session in self._sessions.items()
        }

    def language_id(self, language: str | None) -> int:
        """Model id for a language code. Unknown languages use the universal id."""
        if not language:
            return UNIVERSAL_LANGUAGE_ID
        return self.languages.get(language, UNIVERSAL_LANGUAGE_ID)

    def _run(self, name: str, outputs: list[str], feeds: dict[str, np.ndarray]) -> list:
        wanted = self._inputs[name]
        missing = wanted - feeds.keys()
        if missing:
            raise GameError(f"{name}.onnx expects inputs MeloKopi does not provide: {missing}")
        return self._sessions[name].run(outputs, {k: v for k, v in feeds.items() if k in wanted})

    def _transcribe_chunk(
        self,
        samples: np.ndarray,
        language_id: int,
        steps: int,
        boundary_threshold: float,
        boundary_radius: int,
        presence_threshold: float,
    ) -> list[tuple[float, float, bool]]:
        """Notes of one phrase as ``(duration_seconds, pitch, voiced)``, in order."""
        waveform = np.ascontiguousarray(samples, dtype=np.float32)[None, :]
        duration = np.array([samples.shape[0] / self.sample_rate], dtype=np.float32)
        x_seg, x_est, mask_t = self._run(
            "encoder", ["x_seg", "x_est", "maskT"], {"waveform": waveform, "duration": duration}
        )

        known = np.zeros(mask_t.shape, dtype=bool)
        feeds = {
            "x_seg": x_seg,
            "known_boundaries": known,
            "maskT": mask_t,
            "language": np.array([language_id], dtype=np.int64),
            "threshold": np.array(boundary_threshold, dtype=np.float32),
            "radius": np.array(boundary_radius, dtype=np.int64),
        }
        boundaries = known
        if self.loop:
            for step in range(steps):
                feeds["prev_boundaries"] = boundaries
                feeds["t"] = np.array([step / steps], dtype=np.float32)
                (boundaries,) = self._run("segmenter", ["boundaries"], feeds)
        else:
            (boundaries,) = self._run("segmenter", ["boundaries"], feeds)

        durations, mask_n = self._run(
            "bd2dur", ["durations", "maskN"], {"boundaries": boundaries, "maskT": mask_t}
        )
        presence, scores = self._run(
            "estimator",
            ["presence", "scores"],
            {
                "x_est": x_est,
                "boundaries": boundaries,
                "maskT": mask_t,
                "maskN": mask_n,
                "threshold": np.array(presence_threshold, dtype=np.float32),
            },
        )
        return [
            (float(durations[0, i]), float(scores[0, i]), bool(presence[0, i]))
            for i in range(mask_n.shape[1])
            if mask_n[0, i]
        ]

    def transcribe(
        self,
        mono: np.ndarray,
        language: str | None = None,
        steps: int = 8,
        boundary_threshold: float = 0.2,
        boundary_radius_seconds: float = 0.02,
        presence_threshold: float = 0.2,
        progress: Callable[[float], None] | None = None,
    ) -> list[RawNote]:
        """Transcribe a mono recording sampled at ``self.sample_rate``."""
        chunks = Slicer(self.sample_rate).slice(np.asarray(mono, dtype=np.float32))
        language_id = self.language_id(language)
        radius = max(1, round(boundary_radius_seconds / self.timestep))
        total = sum(c.samples.shape[0] for c in chunks) or 1
        done = 0
        notes: list[RawNote] = []
        for chunk in chunks:
            done += chunk.samples.shape[0]
            if chunk.samples.shape[0] >= self.sample_rate // 20:  # skip slivers under 50 ms
                result = self._transcribe_chunk(
                    chunk.samples, language_id, steps, boundary_threshold, radius,
                    presence_threshold,
                )  # fmt: skip
                _append_chunk_notes(notes, chunk, result, self.sample_rate)
            if progress is not None:
                progress(done / total)
        return notes


def _append_chunk_notes(
    notes: list[RawNote],
    chunk: Chunk,
    result: list[tuple[float, float, bool]],
    sample_rate: int,
) -> None:
    """Place the notes of one phrase on the recording's time axis."""
    time = chunk.start / sample_rate
    first = True
    for duration, pitch, voiced in result:
        start, end = time, time + duration
        time = end
        if not voiced or duration <= 0:
            first = False
            continue
        previous = notes[-1] if notes else None
        if (
            first
            and chunk.forced
            and previous is not None
            and abs(previous.end - start) < 1e-3
            and round(previous.pitch) == round(pitch)
        ):
            # A forced cut ran through a held note: glue the two halves back together.
            weight = (previous.end - previous.start) / (end - previous.start)
            merged_pitch = previous.pitch * weight + pitch * (1 - weight)
            notes[-1] = RawNote(previous.start, end, merged_pitch)
        else:
            notes.append(RawNote(start, end, pitch))
        first = False
