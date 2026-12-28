"""Measure note accuracy against the Children's Song Dataset.

    python3 -I tools/export/evaluate_notes.py samples/csd/CSD.zip kr001a kr007a en001a ...

The dataset (https://zenodo.org/records/4785016, CC BY-NC-SA 4.0) holds unaccompanied
recordings of children's songs with a hand-made transcription of every note. For each named
song this runs the Rust program on the recording, without vocal separation, and matches the
notes it found with the transcription the way ``compare_runs.py`` does: a note counts as found
when a transcribed note of the same pitch starts within 50 ms (or 100 ms) of it.

Only the standard library is used, and the archive is treated as data: the named recordings
and transcriptions are copied out of it under fixed names, nothing in it is run.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import zipfile
from pathlib import Path


def match(found: list, truth: list, tolerance: float) -> tuple[float, float, float]:
    """Precision, recall and F1 of ``found`` against ``truth``, both ``[start, end, pitch]``."""
    used = [False] * len(truth)
    hits = 0
    for start, _end, pitch in found:
        best, best_gap = None, tolerance
        for j, (other_start, _other_end, other_pitch) in enumerate(truth):
            gap = abs(other_start - start)
            if not used[j] and gap <= best_gap and round(other_pitch) == round(pitch):
                best, best_gap = j, gap
        if best is not None:
            used[best] = True
            hits += 1
    precision = hits / len(found) if found else 0.0
    recall = hits / len(truth) if truth else 0.0
    f1 = 2 * hits / (len(found) + len(truth)) if found or truth else 1.0
    return precision, recall, f1


def transcription(text: str) -> list[list[float]]:
    rows = csv.DictReader(io.StringIO(text))
    return [[float(r["start"]), float(r["end"]), float(r["pitch"])] for r in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("archive", type=Path, help="CSD.zip")
    parser.add_argument("songs", nargs="+", help="song ids, e.g. kr001a en014b")
    parser.add_argument("--program", type=Path, default=Path("target/release/melokopi"))
    parser.add_argument("--work", type=Path, default=Path("melokopi-out/csd"))
    parser.add_argument("--model", default="medium")
    args = parser.parse_args()

    args.work.mkdir(parents=True, exist_ok=True)
    totals = {0.05: [0.0, 0.0, 0.0], 0.1: [0.0, 0.0, 0.0]}
    with zipfile.ZipFile(args.archive) as bundle:
        for song in args.songs:
            if not song.isalnum():
                raise SystemExit(f"not a song id: {song}")
            language = {"kr": "korean", "en": "english"}[song[:2]]
            truth = transcription(bundle.read(f"CSD/{language}/csv/{song}.csv").decode("utf-8"))
            wav = args.work / f"{song}.wav"
            wav.write_bytes(bundle.read(f"CSD/{language}/wav/{song}.wav"))
            dump = args.work / f"{song}.json"
            command = [
                args.program, wav, "--no-separate", "--model", args.model,
                "-l", {"kr": "ko", "en": "en"}[song[:2]],
                "-o", args.work / "out", "--dump", dump,
            ]  # fmt: skip
            subprocess.run(command, check=True, capture_output=True)
            found = json.loads(dump.read_text())["kept_notes"]
            line = f"{song}: {len(truth):4d} transcribed, {len(found):4d} found"
            for tolerance, total in totals.items():
                scores = match(found, truth, tolerance)
                for index, score in enumerate(scores):
                    total[index] += score
                precision, recall, f1 = scores
                line += (
                    f" | {tolerance * 1000:.0f} ms: P {precision:.3f} R {recall:.3f} F1 {f1:.3f}"
                )
            print(line, flush=True)
    count = len(args.songs)
    for tolerance, total in totals.items():
        precision, recall, f1 = (value / count for value in total)
        print(
            f"mean over {count} songs at {tolerance * 1000:.0f} ms: "
            f"P {precision:.3f} R {recall:.3f} F1 {f1:.3f}"
        )


if __name__ == "__main__":
    main()
