"""Check ``reference.py`` and the exported ONNX models against the original Python packages
on whole recordings.

    uv run python tools/export/compare_reference.py samples/audio/*.wav

For every recording this separates the song with Demucs as the `demucs` package does it and
with the ONNX graph and MeloKopi's own steps around it, and finds the beats with the
`beat_this` package and with the ONNX graph, and reports how far the results are apart.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import soxr
import torch
from export_demucs import load as load_demucs
from export_demucs import snr_db, two_stems
from reference import (
    BEAT_RATE,
    DEMUCS_RATE,
    beat_logits,
    beats_from_logits,
    demucs_separate,
    log_mel,
)


def session(path: Path, device: str) -> ort.InferenceSession:
    providers = ["CPUExecutionProvider"]
    if device == "cuda":
        ort.preload_dlls()
        providers.insert(0, "CUDAExecutionProvider")
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=options, providers=providers)


def compare_demucs(song: np.ndarray, onnx: Path, device: str) -> None:
    from demucs.apply import apply_model

    model = load_demucs()
    reference = torch.from_numpy(song).mean(0)
    mean, std = reference.mean(), reference.std() + 1e-8
    started = time.monotonic()
    with torch.inference_mode():
        out = apply_model(model, ((torch.from_numpy(song) - mean) / std)[None],
                          shifts=0, split=True, overlap=0.25, device=device)  # fmt: skip
    expected = two_stems(model, (out * std + mean).cpu())
    torch_seconds = time.monotonic() - started

    graph = session(onnx, device)

    def run(mix: np.ndarray, mag: np.ndarray) -> tuple:
        return graph.run(["spec", "wave"], {"mix": mix, "mag": mag})

    started = time.monotonic()
    got = demucs_separate(run, song)
    onnx_seconds = time.monotonic() - started
    for stem, a, b in zip(("vocals", "accompaniment"), expected, got, strict=True):
        print(f"  demucs {stem:13s}: {snr_db(a, b):6.1f} dB above the difference, "
              f"largest difference {np.abs(a - b).max():.2e}")  # fmt: skip
    print(f"  demucs time: PyTorch {torch_seconds:.1f} s, ONNX + numpy {onnx_seconds:.1f} s "
          f"({graph.get_providers()[0]})")  # fmt: skip


def compare_beats(song: np.ndarray, rate: int, onnx: Path, device: str) -> None:
    from beat_this.inference import Audio2Beats

    mono = song.mean(axis=0, dtype=np.float32)
    tracker = Audio2Beats(checkpoint_path="final0", device=device, dbn=False)
    with torch.inference_mode():
        beats, downbeats = tracker(mono, rate)
        spect_torch = tracker.signal2spect(mono, rate).cpu().numpy()
        frames = tracker.spect2frames(torch.from_numpy(spect_torch).to(device))
        logits_torch = [t.cpu().numpy() for t in frames]

    graph = session(onnx, device)

    def run(spect: np.ndarray) -> tuple:
        return graph.run(["beat", "downbeat"], {"spect": spect})

    signal = soxr.resample(mono, in_rate=rate, out_rate=BEAT_RATE)
    spect = log_mel(signal)
    print(
        f"  mel spectrogram: {spect.shape}, largest difference "
        f"{np.abs(spect - spect_torch).max():.2e} (values up to {spect_torch.max():.2f})"
    )
    beat, downbeat = beat_logits(run, spect)
    for name, a, b in (("beat", logits_torch[0], beat), ("downbeat", logits_torch[1], downbeat)):
        print(f"  {name} logits: largest difference {np.abs(a - b).max():.2e} "
              f"(span {a.min():.1f} to {a.max():.1f})")  # fmt: skip
    got_beats, got_downbeats = beats_from_logits(beat, downbeat)
    for name, a, b in (("beats", beats, got_beats), ("downbeats", downbeats, got_downbeats)):
        same = a.shape == b.shape and bool(np.all(a == b))
        print(f"  {name}: {len(a)} from the package, {len(b)} from the reference: "
              + ("identical" if same else "DIFFERENT"))  # fmt: skip
        if not same:
            only_a = sorted(set(np.round(a, 3)) - set(np.round(b, 3)))[:10]
            only_b = sorted(set(np.round(b, 3)) - set(np.round(a, 3)))[:10]
            print(f"    only in package: {only_a}\n    only in reference: {only_b}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("audio", type=Path, nargs="+", help="44.1 kHz stereo WAV files")
    parser.add_argument("--onnx-dir", type=Path, default=Path("build/onnx"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--skip", choices=("demucs", "beats"), default=None)
    args = parser.parse_args()
    for path in args.audio:
        data, rate = sf.read(str(path), dtype="float32", always_2d=True)
        song = np.ascontiguousarray(data.T)
        if song.shape[0] == 1:
            song = np.concatenate([song, song])
        print(f"{path.name}: {song.shape[1] / rate:.1f} s at {rate} Hz")
        if args.skip != "demucs":
            if rate != DEMUCS_RATE:
                raise SystemExit("the Demucs comparison needs 44.1 kHz input")
            compare_demucs(song, args.onnx_dir / "htdemucs.onnx", args.device)
        if args.skip != "beats":
            compare_beats(song, rate, args.onnx_dir / "beat_this-final0.onnx", args.device)


if __name__ == "__main__":
    main()
