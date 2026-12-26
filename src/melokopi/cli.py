"""Command line interface."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__
from .models import GAME_MODELS
from .pipeline import DEFAULT_LYRICS, FALLBACK_LYRIC, LANGUAGES, Options, run
from .timeline import tone_name


def _positive_float(text: str) -> float:
    value = float(text)
    if not 20.0 <= value <= 400.0:
        raise argparse.ArgumentTypeError("must be between 20 and 400")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="melokopi",
        description=(
            "Turn the vocal melody of a song into an OpenUtau project (.ustx) with the notes, "
            "the tempo, and the accompaniment on a backing track."
        ),
        epilog=(
            "Model weights are downloaded on first use from their original publishers. Several "
            "of them are licensed for non-commercial use only; see THIRD_PARTY_NOTICES.md."
        ),
    )
    parser.add_argument("input", type=Path, help="song file (anything ffmpeg can read)")
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=Path("melokopi-out"),
        help="where to create the project folder (default: %(default)s)",
    )  # fmt: skip
    parser.add_argument(
        "-l", "--language", choices=LANGUAGES, default=None,
        help="language of the singing; improves note splitting where the model supports it and "
        "picks a fitting placeholder lyric",
    )  # fmt: skip
    parser.add_argument(
        "--model", choices=tuple(GAME_MODELS), default="medium",
        help="size of the GAME note model (default: %(default)s)",
    )  # fmt: skip
    parser.add_argument(
        "--bpm", type=_positive_float, default=None,
        help="tempo of the song, if the detected one is wrong (for example half or double)",
    )  # fmt: skip
    parser.add_argument(
        "--tempo-map", choices=("auto", "on", "off"), default="auto",
        help="follow the beats with tempo changes (on), use one fixed tempo (off), or use one "
        "tempo unless the recording's tempo wanders (default: %(default)s)",
    )  # fmt: skip
    parser.add_argument(
        "--quantize", type=int, choices=(4, 8, 16, 32, 64), default=None,
        help="snap notes to this note value, e.g. 16 for sixteenth notes (default: keep the "
        "singer's timing)",
    )  # fmt: skip
    parser.add_argument(
        "--lyric", default=None,
        help=f"placeholder lyric put on every note (default: {FALLBACK_LYRIC}, or "
        + ", ".join(f"{v} for {k}" for k, v in DEFAULT_LYRICS.items())
        + ")",
    )  # fmt: skip
    parser.add_argument(
        "--transpose", type=int, default=0, metavar="SEMITONES",
        help="shift every note, e.g. 12 or -12 to fit the voicebank's range",
    )  # fmt: skip
    parser.add_argument(
        "--no-separate", dest="separate", action="store_false",
        help="the input is already a solo vocal; skip vocal separation",
    )  # fmt: skip
    parser.add_argument(
        "--keep-faint", action="store_true",
        help="keep notes far quieter than the rest; normally they are dropped as accompaniment "
        "heard through the separated vocal",
    )  # fmt: skip
    parser.add_argument(
        "--midi", action="store_true", help="also write the melody as a MIDI file"
    )  # fmt: skip
    parser.add_argument(
        "--device", choices=("auto", "cuda", "cpu"), default="auto",
        help="where to run the models (default: %(default)s)",
    )  # fmt: skip
    parser.add_argument(
        "--steps", type=int, default=8, metavar="N",
        help="sampling steps of the note model; more is slower and can be more accurate "
        "(default: %(default)s)",
    )  # fmt: skip
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug messages")
    parser.add_argument("--version", action="version", version=f"melokopi {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
        stream=sys.stderr,
    )
    if args.steps < 1:
        print("error: --steps must be at least 1", file=sys.stderr)
        return 2
    if args.bpm is not None and args.tempo_map == "on":
        print("error: --bpm sets one fixed tempo and cannot be combined with --tempo-map on",
              file=sys.stderr)  # fmt: skip
        return 2

    options = Options(
        input=args.input,
        output_dir=args.output_dir,
        language=args.language,
        model=args.model,
        bpm=args.bpm,
        tempo_map={"auto": None, "on": True, "off": False}[args.tempo_map],
        quantize=args.quantize,
        lyric=args.lyric,
        transpose=args.transpose,
        separate=args.separate,
        keep_faint=args.keep_faint,
        midi=args.midi,
        device=args.device,
        steps=args.steps,
    )

    def say(message: str) -> None:
        print(f"[melokopi] {message}", file=sys.stderr, flush=True)

    try:
        result = run(options, say)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except RuntimeError as error:  # AudioError, ModelError, GameError, SeparationError
        if args.verbose:
            raise
        print(f"error: {error}", file=sys.stderr)
        return 1

    grid = result.fit.grid
    print(f"Wrote {result.project}  ({result.seconds:.0f} s)")
    if result.notes:
        low = min(n.tone for n in result.notes)
        high = max(n.tone for n in result.notes)
        print(f"  notes:  {len(result.notes)}, from {tone_name(low)} to {tone_name(high)}")
    else:
        print("  notes:  none")
    if result.fit.follows_beats:
        slowest, fastest = grid.bpm_range
        print(
            f"  tempo:  {slowest:.1f} to {fastest:.1f} BPM, following the beats "
            f"({len(grid.tempos)} tempo changes), {grid.beats_per_bar}/4"
        )
    else:
        print(f"  tempo:  {grid.bpm:g} BPM, {grid.beats_per_bar}/4")
    print(f'  lyric:  every note says "{result.lyric}" until you type the real words')
    for path in result.files[1:]:
        print(f"  also:   {path}")
    for warning in result.warnings:
        print(f"  note:   {warning}")
    print("Open the .ustx in OpenUtau, pick a singer for the Vocal track, then edit away.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
