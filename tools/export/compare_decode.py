"""Hold the Rust decoder against ffmpeg, file by file.

    cargo build --release -p melokopi --example check_decode
    uv run python tools/export/compare_decode.py folder-of-audio-files

For every file the Rust example ``check_decode`` and the Python reference (ffmpeg) decode it to
44.1 kHz stereo. Reported are the lengths, the shift in samples at which the two fit best, and
how far above their difference the signal lies once shifted.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from melokopi import audio


def best_shift(a: np.ndarray, b: np.ndarray, reach: int = 4096) -> int:
    """How many samples later ``b`` says the same as ``a``."""
    n = min(len(a), len(b), 1 << 18)
    size = 1 << (2 * n).bit_length()
    correlation = np.fft.irfft(np.fft.rfft(b[:n], size) * np.conj(np.fft.rfft(a[:n], size)), size)
    lags = np.concatenate([np.arange(reach + 1), np.arange(-reach, 0)])
    values = np.concatenate([correlation[: reach + 1], correlation[-reach:]])
    return int(lags[np.argmax(values)])


def snr_db(a: np.ndarray, b: np.ndarray) -> float:
    noise = float(np.mean((a - b) ** 2))
    return float("inf") if noise == 0 else 10 * np.log10(float(np.mean(a**2)) / noise)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--example", type=Path, default=Path("target/release/examples/check_decode")
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as scratch:
        for path in sorted(args.folder.iterdir()):
            raw = Path(scratch) / "song.f32"
            done = subprocess.run([args.example, path, raw], capture_output=True, check=False)
            if done.returncode != 0:
                print(f"{path.name:14s} Rust failed: {done.stderr.decode().strip()[-200:]}")
                continue
            rust = np.fromfile(raw, dtype="<f4").reshape(2, -1)
            reference = audio.decode(path)
            shift = best_shift(reference[0], rust[0])
            a = reference[:, max(0, -shift) :]
            b = rust[:, max(0, shift) :]
            n = min(a.shape[1], b.shape[1])
            # The first and last instants differ where encoders pad; compare the inside.
            inside = slice(2048, n - 2048)
            print(
                f"{path.name:14s} ffmpeg {reference.shape[1]:8d} samples, Rust {rust.shape[1]:8d} "
                f"({rust.shape[1] - reference.shape[1]:+d}), shift {shift:+d}, "
                f"{snr_db(a[:, inside], b[:, inside]):6.1f} dB above the difference"
            )


if __name__ == "__main__":
    main()
