"""The whole conversion: song file in, OpenUtau project out."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import audio as audio_io
from . import midi, ustx
from .timeline import GridFit, TickNote, fit_grid, to_tick_notes

#: Languages the user can name. GAME has dedicated ids for some; the rest use its universal id.
LANGUAGES = ("ja", "en", "ko", "zh", "yue")

#: Placeholder lyric that the usual phonemizers of each language can sing as typed.
DEFAULT_LYRICS = {"ja": "ら", "ko": "라"}
FALLBACK_LYRIC = "la"


@dataclass
class Options:
    input: Path
    output_dir: Path = Path("melokopi-out")
    language: str | None = None
    model: str = "medium"
    bpm: float | None = None
    tempo_map: bool | None = None
    """Follow the beats with a tempo map (True), use one tempo (False), or decide (None)."""
    quantize: int | None = None
    lyric: str | None = None
    transpose: int = 0
    separate: bool = True
    keep_faint: bool = False
    midi: bool = False
    device: str = "auto"
    steps: int = 8


@dataclass
class Result:
    project: Path
    files: list[Path]
    notes: list[TickNote]
    fit: GridFit
    lyric: str
    seconds: float
    warnings: list[str] = field(default_factory=list)


def _safe_name(stem: str) -> str:
    """A file-system friendly version of the song's file name."""
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", stem).strip(" .")
    return cleaned or "song"


def run(options: Options, say: Callable[[str], None] = lambda message: None) -> Result:
    """Convert one song. ``say`` receives short progress messages."""
    # Imported here so that `melokopi --help` does not have to load PyTorch.
    from .game import GameTranscriber, drop_faint_notes
    from .models import ensure_game_model
    from .separate import separate_vocals
    from .tempo import detect_beats

    started = time.monotonic()
    warnings: list[str] = []
    rate = audio_io.SAMPLE_RATE

    say(f"Reading {options.input.name}")
    song = audio_io.decode(options.input, rate)
    length = audio_io.duration_seconds(song, rate)

    name = _safe_name(options.input.stem)
    out_dir = options.output_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    waves: list[ustx.WaveTrack] = []

    def keep_wave(file_name: str, track_name: str, data, muted: bool = False) -> None:
        path = out_dir / file_name
        audio_io.write_wav(path, data, rate)
        files.append(path)
        waves.append(ustx.WaveTrack(track_name, file_name, length * 1000.0, muted=muted))

    if options.separate:
        say("Separating vocals from the accompaniment (Demucs)")
        vocals, accompaniment = separate_vocals(song, rate, options.device)
        keep_wave("instrumental.wav", "Instrumental", accompaniment)
        keep_wave("vocals.wav", "Original vocal (reference)", vocals, muted=True)
    else:
        vocals = song
        keep_wave("vocals.wav", "Original vocal (reference)", vocals, muted=True)

    model_dir = ensure_game_model(options.model)
    transcriber = GameTranscriber(model_dir, options.device)
    if options.language and options.language not in transcriber.languages:
        warnings.append(
            f"The note model has no dedicated setting for '{options.language}'; its "
            "language-independent mode was used."
        )
    say(f"Transcribing notes (GAME {options.model}, {transcriber.device})")
    transcriber_rate = transcriber.sample_rate
    mono = audio_io.resample(audio_io.to_mono(vocals), rate, transcriber_rate)
    mono = audio_io.normalize_level(mono)
    raw_notes = transcriber.transcribe(mono, language=options.language, steps=options.steps)
    del transcriber
    if options.separate and not options.keep_faint:
        raw_notes, faint = drop_faint_notes(raw_notes, mono, transcriber_rate)
        if faint:
            warnings.append(
                f"Dropped {faint} very faint note{'s' if faint > 1 else ''}, most likely "
                "accompaniment heard through the separated vocal. Use --keep-faint to keep them."
            )
    if not raw_notes:
        warnings.append("No sung notes were found. Is there a voice in this recording?")

    say("Finding the tempo (Beat This!)")
    beats, downbeats = detect_beats(song, rate, options.device)
    fit = fit_grid(beats, downbeats, bpm=options.bpm, follow=options.tempo_map)
    if fit.beat_count < 8:
        warnings.append(
            f"Too few beats were detected to measure the tempo; {fit.grid.bpm:g} BPM was assumed. "
            "Set it with --bpm if you know it."
        )
    elif fit.follows_beats and options.tempo_map is None:
        warnings.append(
            "The tempo of this recording is not steady, so the project follows its beats with "
            "a tempo map. Use --tempo-map off to get one fixed tempo instead."
        )
    elif not fit.steady and not fit.follows_beats:
        warnings.append(
            f"One fixed tempo does not fit this recording (beats stray {fit.residual_ms:.0f} ms "
            "from the grid on average), so the grid lines drift. Notes and audio still line up."
        )
    elif fit.agreement is not None:
        warnings.append(
            f"The beat tracker was unsure in places; {fit.grid.bpm:g} BPM is the tempo that "
            f"{fit.agreement:.0%} of its beats agree on. Set --bpm if the grid looks wrong."
        )

    notes = to_tick_notes(raw_notes, fit.grid, options.quantize, options.transpose)
    lyric = options.lyric or DEFAULT_LYRICS.get(options.language or "", FALLBACK_LYRIC)

    project_path = out_dir / f"{name}.ustx"
    ustx.write(project_path, ustx.Project(name, fit.grid, notes, lyric, waves))
    files.insert(0, project_path)
    if options.midi:
        midi_path = out_dir / f"{name}.mid"
        midi.write(midi_path, notes, fit.grid, lyric)
        files.append(midi_path)

    return Result(
        project=project_path,
        files=files,
        notes=notes,
        fit=fit,
        lyric=lyric,
        seconds=time.monotonic() - started,
        warnings=warnings,
    )
