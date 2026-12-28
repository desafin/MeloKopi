"""Compare two runs of MeloKopi on the same song, stage by stage.

    uv run python tools/export/compare_runs.py a/reference.json b/reference.json

Both the Python reference (``run_reference.py``) and the Rust program (``--dump``) write such a
file. Notes are matched the way the README's accuracy figures are: a note counts as found when
the other run has a note of the same pitch that starts within 50 ms (or 100 ms).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def match(a: list, b: list, tolerance: float) -> float:
    """F1 of two note lists ``[start, end, pitch]``: same rounded pitch, onsets within
    ``tolerance`` seconds, every note used once."""
    if not a and not b:
        return 1.0
    used = [False] * len(b)
    hits = 0
    for start, _end, pitch in a:
        best, best_gap = None, tolerance
        for j, (other_start, _other_end, other_pitch) in enumerate(b):
            gap = abs(other_start - start)
            if not used[j] and gap <= best_gap and round(other_pitch) == round(pitch):
                best, best_gap = j, gap
        if best is not None:
            used[best] = True
            hits += 1
    return 2 * hits / (len(a) + len(b))


def describe(a: dict, b: dict) -> list[str]:
    lines = []
    for key in ("raw_notes", "kept_notes"):
        if key in a and key in b:
            lines.append(
                f"{key:11s}: {len(a[key]):4d} and {len(b[key]):4d}, "
                f"agreement {match(a[key], b[key], 0.05):.3f} (50 ms), "
                f"{match(a[key], b[key], 0.1):.3f} (100 ms)"
            )
    for key in ("beats", "downbeats"):
        x, y = a[key], b[key]
        if x == y:
            lines.append(f"{key:11s}: {len(x):4d} identical")
        else:
            far = sum(1 for t in x if min((abs(t - u) for u in y), default=9.0) > 0.0201)
            far += sum(1 for u in y if min((abs(t - u) for t in x), default=9.0) > 0.0201)
            lines.append(
                f"{key:11s}: {len(x):4d} and {len(y):4d}, "
                f"{far} more than one frame (20 ms) from any beat of the other run"
            )
    ga, gb = a["grid"], b["grid"]
    same_grid = (
        ga["bpm"] == gb["bpm"]
        and ga["beats_per_bar"] == gb["beats_per_bar"]
        and abs(ga["origin"] - gb["origin"]) < 1e-6
        and ga["changes"] == gb["changes"]
    )
    lines.append(
        f"grid       : {ga['bpm']:g} and {gb['bpm']:g} BPM, {ga['beats_per_bar']}/4 and "
        f"{gb['beats_per_bar']}/4, {len(ga['changes'])} and {len(gb['changes'])} tempo "
        f"changes: {'identical' if same_grid else 'different'}"
    )
    ta, tb = a["tick_notes"], b["tick_notes"]
    exact = len({tuple(n) for n in ta} & {tuple(n) for n in tb})
    lines.append(f"tick_notes : {len(ta):4d} and {len(tb):4d}, {exact} exactly equal")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    a = json.loads(args.first.read_text(encoding="utf-8"))
    b = json.loads(args.second.read_text(encoding="utf-8"))
    print("\n".join(describe(a, b)))


if __name__ == "__main__":
    main()
