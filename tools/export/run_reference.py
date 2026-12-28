"""Run the Python implementation on a song and keep what it computed along the way.

    uv run python tools/export/run_reference.py song.wav --out melokopi-out/reference

Next to the usual output this writes ``reference.json`` with the notes as the model heard them
(before and after the faint ones are dropped), the beats and downbeats, the fitted grid and
the notes on the grid. The Rust implementation is compared against these stage by stage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from melokopi import game, pipeline, tempo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, default=Path("melokopi-out/reference"))
    parser.add_argument("--language", default=None)
    parser.add_argument("--model", default="medium")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-separate", dest="separate", action="store_false")
    args = parser.parse_args()

    seen: dict = {}

    transcribe = game.GameTranscriber.transcribe

    def keep_notes(self, *a, **kw):
        notes = transcribe(self, *a, **kw)
        seen["raw_notes"] = [[n.start, n.end, n.pitch] for n in notes]
        return notes

    drop = game.drop_faint_notes

    def keep_kept(notes, mono, rate):
        kept, dropped = drop(notes, mono, rate)
        seen["kept_notes"] = [[n.start, n.end, n.pitch] for n in kept]
        return kept, dropped

    detect = tempo.detect_beats

    def keep_beats(*a, **kw):
        beats, downbeats = detect(*a, **kw)
        seen["beats"] = [float(t) for t in beats]
        seen["downbeats"] = [float(t) for t in downbeats]
        return beats, downbeats

    game.GameTranscriber.transcribe = keep_notes
    game.drop_faint_notes = keep_kept
    tempo.detect_beats = keep_beats

    options = pipeline.Options(
        input=args.input, output_dir=args.out, language=args.language, model=args.model,
        device=args.device, separate=args.separate, midi=True,
    )  # fmt: skip
    result = pipeline.run(options, lambda message: print(f"[reference] {message}", flush=True))
    grid = result.fit.grid
    seen.update(
        grid={
            "bpm": grid.bpm,
            "origin": grid.origin,
            "beats_per_bar": grid.beats_per_bar,
            "changes": [list(c) for c in grid.changes],
        },  # fmt: skip
        fit={
            "beat_count": result.fit.beat_count,
            "residual_ms": result.fit.residual_ms,
            "steady": result.fit.steady,
            "follows_beats": result.fit.follows_beats,
            "agreement": result.fit.agreement,
        },  # fmt: skip
        tick_notes=[[n.position, n.duration, n.tone] for n in result.notes],
        lyric=result.lyric,
        warnings=result.warnings,
        seconds=result.seconds,
    )
    target = result.project.parent / "reference.json"
    target.write_text(json.dumps(seen), encoding="utf-8")
    print(f"Wrote {target}: {len(seen.get('raw_notes', []))} raw notes, "
          f"{len(result.notes)} notes on the grid, {len(seen['beats'])} beats, "
          f"{grid.bpm:g} BPM, {result.seconds:.0f} s")  # fmt: skip


if __name__ == "__main__":
    main()
