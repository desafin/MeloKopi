"""Write the fixtures the Rust signal-processing tests compare against.

    uv run python tools/export/make_dsp_fixtures.py

Runs ``reference.py`` on signals that both sides can generate from a formula and stores a
sample of the results in ``crates/melokopi/tests/fixtures/dsp.json``. No model is needed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import reference as ref

OUT = Path("crates/melokopi/tests/fixtures/dsp.json")


def test_signal(length: int, rate: int, seed: int) -> np.ndarray:
    """Two sine tones and noise from a linear congruential generator.

    The Rust tests build the same signal (``tests/dsp.rs``); keep the two in step.
    """
    out = np.empty(length, dtype=np.float64)
    state = seed
    for n in range(length):
        state = (state * 1103515245 + 12345) % 2147483648
        noise = state / 2147483648.0 * 2.0 - 1.0
        out[n] = (
            0.4 * math.sin(2.0 * math.pi * 220.0 * n / rate)
            + 0.2 * math.sin(2.0 * math.pi * 3520.5 * n / rate + 0.5)
            + 0.05 * noise
        )
    return out.astype(np.float32)


def sample_positions(shape: tuple[int, ...], count: int, seed: int) -> list[tuple[int, ...]]:
    rng = np.random.default_rng(seed)
    return sorted({tuple(int(rng.integers(0, n)) for n in shape) for _ in range(count)})


def demucs_spec_case(length: int, seed: int) -> dict:
    wave = np.stack([test_signal(length, 44100, seed), test_signal(length, 44100, seed + 1)])
    spec = ref.demucs_spec(wave)
    mag = ref.to_channels(spec)
    back = ref.demucs_ispec(spec, length)
    return {
        "length": length,
        "seed": seed,
        "frames": spec.shape[-1],
        # mag is laid out as the model takes it: (2 * channels, bins, frames).
        "mag": [[*p, float(mag[p])] for p in sample_positions(mag.shape, 150, seed)],
        "mag_abs_sum": float(np.abs(mag.astype(np.float64)).sum()),
        "inverse": [[*p, float(back[p])] for p in sample_positions(back.shape, 60, seed + 7)],
        "inverse_error": float(np.abs(back - wave).max()),
    }


def log_mel_case(length: int, seed: int) -> dict:
    signal = test_signal(length, ref.BEAT_RATE, seed)
    spect = ref.log_mel(signal)
    return {
        "length": length,
        "seed": seed,
        "frames": spect.shape[0],
        "values": [[*p, float(spect[p])] for p in sample_positions(spect.shape, 150, seed)],
        "frame_sums": [float(v) for v in spect.astype(np.float64).sum(axis=1)],
    }


def peaks_case(seed: int, length: int) -> dict:
    rng = np.random.default_rng(seed)
    # Smooth bumps with a few flat tops and near-ties, like real beat activations.
    beat = rng.normal(-4.0, 1.5, length)
    for centre in rng.choice(length, size=max(2, length // 25), replace=False):
        width = int(rng.integers(1, 4))
        beat[max(0, centre - width) : centre + width + 1] += rng.uniform(4.0, 9.0)
    beat = np.round(beat, 1).astype(np.float32)  # rounding makes equal neighbours likely
    downbeat = np.round(beat - rng.uniform(0.0, 6.0, length), 1).astype(np.float32)
    beats, downbeats = ref.beats_from_logits(beat, downbeat)
    return {
        "beat": [float(v) for v in beat],
        "downbeat": [float(v) for v in downbeat],
        "beats": [float(v) for v in beats],
        "downbeats": [float(v) for v in downbeats],
    }


def main() -> None:
    filters = ref.mel_filterbank()
    weight = ref.demucs_weight()
    normal = np.stack([test_signal(4000, 44100, 5), 0.5 * test_signal(4000, 44100, 6) + 0.01])
    reference = normal.mean(axis=0)
    fixtures = {
        "demucs_spec": [
            demucs_spec_case(6000, 1),
            demucs_spec_case(1024, 3),
            demucs_spec_case(2500, 9),
        ],
        "mel_filterbank": {
            "shape": list(filters.shape),
            "column_sums": [float(v) for v in filters.sum(axis=0)],
            "values": [[*p, float(filters[p])] for p in sample_positions(filters.shape, 400, 0)],
            "nonzero": int(np.count_nonzero(filters)),
        },
        "log_mel": [log_mel_case(22050, 2), log_mel_case(441, 4), log_mel_case(5000, 8)],
        "beat_plan": [
            {"total": total, "chunks": [list(c) for c in ref.beat_plan(total)]}
            for total in (1, 10, 100, 1487, 1488, 1489, 1500, 1501, 2975, 2976, 2977, 3000, 8573)
        ],
        "peaks": [
            peaks_case(seed, length) for seed, length in ((0, 300), (1, 300), (2, 40), (3, 7))
        ]
        + [{"beat": [], "downbeat": [], "beats": [], "downbeats": []}],
        "demucs_plan": [
            {"length": length, "segments": [list(c) for c in ref.demucs_plan(length)]}
            for length in (1, 1000, 343979, 343980, 343981, 257985, 515970, 601965, 7560000)
        ],
        "demucs_weight": [
            [i, float(weight[i])]
            for i in (0, 1, 2, 1000, 171988, 171989, 171990, 171991, 343978, 343979)
        ],
        "normalize": {
            "seeds": [5, 6],
            "length": 4000,
            "mean": float(reference.mean()),
            "std": float(reference.std(ddof=1)),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(fixtures, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
