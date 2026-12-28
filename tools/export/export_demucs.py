"""Export the Demucs ``htdemucs`` separation network to ONNX and check it against PyTorch.

HTDemucs works on the waveform and on its spectrogram at the same time. ONNX has no inverse
short-time Fourier transform, so the exported graph is the network between the two transforms:

    inputs   mix   (1, 2, 343980)        the segment, 7.8 s of stereo at 44.1 kHz
             mag   (1, 4, 2048, 336)     its spectrogram, real and imaginary part per channel
    outputs  spec  (1, 2, 4, 2048, 336)  spectrogram of each stem, same layout
             wave  (1, 2, 2, 343980)     waveform part of each stem

A stem is the inverse transform of its ``spec`` plus its ``wave``. MeloKopi needs two stems
only, so the graph returns the vocals (0) and the sum of drums, bass and other (1).
``reference.py`` holds the transforms and the cutting of a song into segments.

    uv run --with onnx --with onnxscript python tools/export/export_demucs.py \
        --out build/onnx/htdemucs.onnx

The programs carry this graph without its weights, which they fetch from the author of
Demucs. After an export, ``pack_demucs.py`` takes the weights out of the file written here.

``HTDemucsCore.forward`` follows ``demucs.htdemucs.HTDemucs.forward`` (MIT License, Copyright
(c) Meta Platforms, Inc. and affiliates); see THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from clean import clean_file
from demucs.htdemucs import HTDemucs
from demucs.pretrained import get_model
from einops import rearrange
from reference import DEMUCS_SEGMENT, demucs_segment, demucs_spec, to_channels

STEMS = ("vocals", "accompaniment")


def load(name: str = "htdemucs") -> HTDemucs:
    bag = get_model(name)
    if len(bag.models) != 1 or not isinstance(bag.models[0], HTDemucs):
        raise ValueError(f"'{name}' is not a single HTDemucs model")
    model = bag.models[0].eval()
    if not (model.cac and model.use_train_segment):
        raise ValueError("this export expects a model with complex-as-channels output")
    if int(model.segment * model.samplerate) != DEMUCS_SEGMENT:
        raise ValueError("unexpected segment length")
    return model


class HTDemucsCore(torch.nn.Module):
    """HTDemucs between its spectrogram and its inverse spectrogram."""

    def __init__(self, model: HTDemucs) -> None:
        super().__init__()
        self.model = model
        vocals = model.sources.index("vocals")
        others = [i for i in range(len(model.sources)) if i != vocals]
        self.vocals = vocals
        self.others = others

    def _two_stems(self, x: torch.Tensor) -> torch.Tensor:
        """``(batch, sources, ...)`` to ``(batch, 2, ...)``: vocals, and everything else."""
        rest = x[:, self.others].sum(dim=1)
        return torch.stack([x[:, self.vocals], rest], dim=1)

    def forward(self, mix: torch.Tensor, mag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.model
        length = mix.shape[-1]
        x = mag
        B, C, Fq, T = x.shape

        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) / (1e-5 + std)

        xt = mix
        meant = xt.mean(dim=(1, 2), keepdim=True)
        stdt = xt.std(dim=(1, 2), keepdim=True)
        xt = (xt - meant) / (1e-5 + stdt)

        saved = []  # skip connections of the spectrogram branch
        saved_t = []  # and of the waveform branch
        lengths = []
        lengths_t = []
        for idx, encode in enumerate(m.encoder):
            lengths.append(x.shape[-1])
            inject = None
            if idx < len(m.tencoder):
                lengths_t.append(xt.shape[-1])
                tenc = m.tencoder[idx]
                xt = tenc(xt)
                if not tenc.empty:
                    saved_t.append(xt)
                else:
                    inject = xt
            x = encode(x, inject)
            if idx == 0 and m.freq_emb is not None:
                frs = torch.arange(x.shape[-2], device=x.device)
                emb = m.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                x = x + m.freq_emb_scale * emb
            saved.append(x)

        if m.crosstransformer:
            if m.bottom_channels:
                f = x.shape[2]
                x = rearrange(x, "b c f t-> b c (f t)")
                x = m.channel_upsampler(x)
                x = rearrange(x, "b c (f t)-> b c f t", f=f)
                xt = m.channel_upsampler_t(xt)
            x, xt = m.crosstransformer(x, xt)
            if m.bottom_channels:
                x = rearrange(x, "b c f t-> b c (f t)")
                x = m.channel_downsampler(x)
                x = rearrange(x, "b c (f t)-> b c f t", f=f)
                xt = m.channel_downsampler_t(xt)

        for idx, decode in enumerate(m.decoder):
            skip = saved.pop(-1)
            x, pre = decode(x, skip, lengths.pop(-1))
            offset = m.depth - len(m.tdecoder)
            if idx >= offset:
                tdec = m.tdecoder[idx - offset]
                length_t = lengths_t.pop(-1)
                if tdec.empty:
                    pre = pre[:, :, 0]
                    xt, _ = tdec(pre, None, length_t)
                else:
                    skip = saved_t.pop(-1)
                    xt, _ = tdec(xt, skip, length_t)

        S = len(m.sources)
        x = x.view(B, S, -1, Fq, T)
        x = x * std[:, None] + mean[:, None]
        xt = xt.view(B, S, -1, length)
        xt = xt * stdt[:, None] + meant[:, None]
        return self._two_stems(x), self._two_stems(xt)


def example_inputs(wave: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    mag = to_channels(demucs_spec(wave))
    return torch.from_numpy(wave[None]), torch.from_numpy(mag[None])


def export(model: HTDemucs, out: Path, wave: np.ndarray) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        HTDemucsCore(model).eval(),
        example_inputs(wave),
        str(out),
        input_names=["mix", "mag"],
        output_names=["spec", "wave"],
        external_data=False,
        dynamo=True,
    )
    clean_file(out)


def two_stems(model: HTDemucs, stems: torch.Tensor) -> np.ndarray:
    """PyTorch's ``(1, sources, channels, samples)`` as ``(2, channels, samples)``."""
    vocals = model.sources.index("vocals")
    rest = [i for i in range(len(model.sources)) if i != vocals]
    return np.stack([stems[0, vocals].numpy(), stems[0, rest].sum(dim=0).numpy()])


def snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    noise = float(np.sum((reference - estimate) ** 2))
    return 10.0 * np.log10(float(np.sum(reference**2)) / max(noise, 1e-30))


def check(model: HTDemucs, out: Path, waves: dict[str, np.ndarray]) -> float:
    """Lowest signal-to-difference ratio between the original model and the ONNX graph with
    MeloKopi's own transforms around it, over the given segments."""
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])

    def run(mix: np.ndarray, mag: np.ndarray) -> tuple:
        return session.run(["spec", "wave"], {"mix": mix, "mag": mag})

    worst = float("inf")
    for name, wave in waves.items():
        with torch.inference_mode():
            expected = two_stems(model, model(torch.from_numpy(wave[None])))
        got = demucs_segment(run, wave)
        for stem, a, b in zip(STEMS, expected, got, strict=True):
            ratio = snr_db(a, b)
            worst = min(worst, ratio)
            print(f"  {name:8s} {stem:13s}: {ratio:6.1f} dB above the difference, "
                  f"largest difference {np.abs(a - b).max():.2e}")  # fmt: skip
    return worst


def test_segments(audio: Path | None) -> dict[str, np.ndarray]:
    """Segments to compare on: noise, and pieces of a real song if one is given."""
    rng = np.random.default_rng(0)
    waves = {"noise": (0.1 * rng.standard_normal((2, DEMUCS_SEGMENT))).astype(np.float32)}
    if audio is not None:
        import soundfile as sf

        data, rate = sf.read(str(audio), dtype="float32", always_2d=True)
        if rate != 44100 or data.shape[1] != 2:
            raise ValueError("the test recording must be 44.1 kHz stereo")
        song = data.T
        for number, start in enumerate((20.0, 60.0, 100.0)):
            first = int(start * rate)
            piece = song[:, first : first + DEMUCS_SEGMENT]
            if piece.shape[1] == DEMUCS_SEGMENT:
                waves[f"song {number + 1}"] = np.ascontiguousarray(piece)
    return waves


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("build/onnx/htdemucs.onnx"))
    parser.add_argument("--audio", type=Path, help="a 44.1 kHz stereo WAV file to check with")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    model = load()
    waves = test_segments(args.audio)
    if not args.check_only:
        export(model, args.out, next(iter(waves.values())))
        print(f"Wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    worst = check(model, args.out, waves)
    print(f"Lowest ratio: {worst:.1f} dB")
    if worst < 60.0:
        raise SystemExit("The ONNX model does not reproduce the PyTorch model.")


if __name__ == "__main__":
    main()
