"""Hold what the Rust example ``check_models`` computed against the Python reference.

cargo run --release -p melokopi --example check_models -- song.wav build/onnx out/
uv run python tools/export/compare_rust.py song.wav out/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import soxr
from export_demucs import snr_db
from reference import BEAT_RATE, beat_logits, beats_from_logits, demucs_separate, log_mel


def session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def raw(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype="<f4").reshape(2, -1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("audio", type=Path, help="the 44.1 kHz WAV file the example was run on")
    parser.add_argument("out", type=Path, help="the example's output folder")
    parser.add_argument("--onnx-dir", type=Path, default=Path("build/onnx"))
    args = parser.parse_args()

    data, rate = sf.read(str(args.audio), dtype="float32", always_2d=True)
    song = np.ascontiguousarray(data.T)
    if song.shape[0] == 1:
        song = np.concatenate([song, song])
    decoded = raw(args.out / "song.f32")
    if rate == 44100:
        same = decoded.shape == song.shape
        print(f"decoding: {decoded.shape[1]} samples, largest difference "
              f"{np.abs(decoded - song).max() if same else 'n/a (lengths differ)'}")  # fmt: skip

    # Beats: from the audio as Rust decoded it, so that only the beat tracking is compared.
    graph = session(args.onnx_dir / "beat_this-final0.onnx")
    mono = decoded.mean(axis=0, dtype=np.float32)
    spect = log_mel(soxr.resample(mono, in_rate=44100, out_rate=BEAT_RATE))
    if (args.out / "mel.f32").exists():
        # The top bands lie in the transition band of the resampler's low-pass, where the Rust
        # resampler and soxr agree less closely than below it.
        got = np.fromfile(args.out / "mel.f32", dtype="<f4").reshape(-1, spect.shape[1])
        gap = np.abs(got - spect).max(axis=0) if got.shape == spect.shape else None
        print(
            f"mel spectrogram: {got.shape[0]} frames, largest difference "
            + ("n/a (shapes differ)" if gap is None else f"{gap[:-8].max():.1e} in the lower "
               f"{len(gap) - 8} bands, {gap[-8:].max():.1e} in the top 8")
        )  # fmt: skip
    beat, downbeat = beat_logits(lambda s: graph.run(["beat", "downbeat"], {"spect": s}), spect)
    beats, downbeats = beats_from_logits(beat, downbeat)
    got = json.loads((args.out / "beats.json").read_text())
    for name, a, b in (("beats", beats, got["beats"]), ("downbeats", downbeats, got["downbeats"])):
        b = np.asarray(b)
        if a.shape == b.shape and np.all(a == b):
            print(f"{name}: {len(a)} identical")
        else:
            moved = sum(1 for t in a if np.abs(b - t).min(initial=9.0) > 1e-9)
            far = sum(1 for t in a if np.abs(b - t).min(initial=9.0) > 0.0201)
            print(f"{name}: {len(a)} in the reference, {len(b)} from Rust; {moved} reference "
                  f"beats have no exact partner, {far} none within one frame (20 ms)")  # fmt: skip

    if (args.out / "vocals.f32").exists():
        graph = session(args.onnx_dir / "htdemucs.onnx")
        expected = demucs_separate(
            lambda mix, mag: graph.run(["spec", "wave"], {"mix": mix, "mag": mag}), decoded
        )
        for index, name in enumerate(("vocals", "accompaniment")):
            stem = raw(args.out / f"{name}.f32")
            print(f"{name}: {snr_db(expected[index], stem):.1f} dB above the difference, "
                  f"largest difference {np.abs(expected[index] - stem).max():.2e}")  # fmt: skip


if __name__ == "__main__":
    main()
