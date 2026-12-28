"""Export the Beat This! beat tracker to ONNX and check the result against PyTorch.

The exported graph is the network only: log-mel spectrogram in, beat and downbeat logits out.
Computing the spectrogram, cutting long songs into chunks and picking the peaks stay outside
the graph (see ``reference.py`` for the steps, as the Rust code implements them).

    uv run --with onnx --with onnxscript python tools/export/export_beat_this.py \
        --out build/onnx/beat_this-final0.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from beat_this.inference import load_model
from clean import clean_file
from rotary_embedding_torch import RotaryEmbedding

#: The longest input the tracker is ever given: Beat This! cuts songs into chunks of 1500 frames.
CHUNK_FRAMES = 1500
MEL_BINS = 128


class Logits(torch.nn.Module):
    """The model with a tuple as output instead of a dictionary."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, spect: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.model(spect)
        return out["beat"], out["downbeat"]


def load(checkpoint: str) -> torch.nn.Module:
    model = load_model(checkpoint, "cpu")
    # The rotary position embedding keeps a cache of the positions it has computed and
    # updates it during the forward pass. The exporter cannot translate a model that changes
    # its own buffers, and the cache only saves time, so it is switched off.
    for module in model.modules():
        if isinstance(module, RotaryEmbedding):
            module.cache_if_possible = False
    return model


def export(checkpoint: str, out: Path) -> None:
    model = Logits(load(checkpoint)).eval()
    example = torch.randn(1, CHUNK_FRAMES, MEL_BINS)
    frames = torch.export.Dim("frames", min=16, max=CHUNK_FRAMES)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (example,),
        str(out),
        input_names=["spect"],
        output_names=["beat", "downbeat"],
        dynamic_shapes={"spect": {1: frames}},
        external_data=False,
        dynamo=True,
    )
    clean_file(out)


def check(checkpoint: str, out: Path) -> float:
    """Largest difference between the ONNX and the PyTorch logits over several input lengths."""
    model = load_model(checkpoint, "cpu")  # as the beat_this package runs it, cache and all
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    worst = 0.0
    for length in (CHUNK_FRAMES, 1499, 700, 137, 16):
        # Log-mel values are log1p(1000 * magnitude): between 0 and about 8.
        spect = rng.uniform(0.0, 8.0, (1, length, MEL_BINS)).astype(np.float32)
        with torch.inference_mode():
            logits = model(torch.from_numpy(spect))
            expected = [logits["beat"].numpy(), logits["downbeat"].numpy()]
        got = session.run(["beat", "downbeat"], {"spect": spect})
        for name, a, b in zip(("beat", "downbeat"), expected, got, strict=True):
            assert a.shape == b.shape == (1, length), (name, a.shape, b.shape)
            diff = float(np.abs(a - b).max())
            worst = max(worst, diff)
            print(f"  {length:5d} frames, {name:8s}: max |difference| = {diff:.2e} "
                  f"(logits span {a.min():.1f} to {a.max():.1f})")  # fmt: skip
    return worst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="final0")
    parser.add_argument("--out", type=Path, default=Path("build/onnx/beat_this-final0.onnx"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not args.check_only:
        export(args.checkpoint, args.out)
        print(f"Wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    worst = check(args.checkpoint, args.out)
    print(f"Largest difference: {worst:.2e}")
    if worst > 1e-3:
        raise SystemExit("The ONNX model does not reproduce the PyTorch model.")


if __name__ == "__main__":
    main()
