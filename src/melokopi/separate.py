"""Splitting a song into vocals and accompaniment with Demucs."""

from __future__ import annotations

import logging

import numpy as np

from .audio import resample

log = logging.getLogger(__name__)


class SeparationError(RuntimeError):
    """The song could not be separated."""


def pick_torch_device(device: str) -> str:
    """Resolve ``auto``/``cuda``/``cpu`` to a device PyTorch can use right now."""
    import torch

    if device == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if device == "cuda":
        raise SeparationError("No CUDA GPU is available to PyTorch. Run with --device cpu.")
    return "cpu"


def separate_vocals(
    audio: np.ndarray,
    sample_rate: int,
    device: str = "auto",
    model: str = "htdemucs",
) -> tuple[np.ndarray, np.ndarray]:
    """Split a stereo song into ``(vocals, accompaniment)``.

    Both results have the shape and sample rate of the input. The accompaniment is the sum of
    every stem that is not vocals.
    """
    import torch
    from demucs.api import Separator

    if not log.isEnabledFor(logging.DEBUG):
        # Demucs fetches its weights through the Hugging Face hub, which reminds anonymous
        # users on every call that they could log in. No account is needed here.
        try:
            from huggingface_hub.utils import logging as hub_logging

            hub_logging.set_verbosity_error()
        except ImportError:
            pass
    target = pick_torch_device(device)

    def run(on: str) -> tuple[dict[str, torch.Tensor], int]:
        separator = Separator(model=model, device=on, progress=False)
        _, stems = separator.separate_tensor(torch.from_numpy(audio), sample_rate)
        return stems, separator.samplerate

    try:
        try:
            stems, stem_rate = run(target)
        except torch.OutOfMemoryError:
            if target != "cuda" or device == "cuda":
                raise
            log.warning("Not enough GPU memory for separation, retrying on CPU (slow).")
            torch.cuda.empty_cache()
            stems, stem_rate = run("cpu")
    except torch.OutOfMemoryError as error:
        raise SeparationError(
            "Not enough GPU memory to separate this song. Close other GPU programs or run with "
            "--device cpu."
        ) from error
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "vocals" not in stems:
        raise SeparationError(f"Demucs model '{model}' has no vocals stem")
    vocals = stems["vocals"].cpu().numpy()
    rest = [stem.cpu().numpy() for name, stem in stems.items() if name != "vocals"]
    accompaniment = np.sum(rest, axis=0, dtype=np.float32)
    return _fit(vocals, stem_rate, audio, sample_rate), _fit(
        accompaniment, stem_rate, audio, sample_rate
    )


def _fit(stem: np.ndarray, stem_rate: int, like: np.ndarray, sample_rate: int) -> np.ndarray:
    """Bring a stem back to the input's sample rate and exact length."""
    if stem_rate != sample_rate:
        stem = np.stack([resample(channel, stem_rate, sample_rate) for channel in stem])
    length = like.shape[-1]
    if stem.shape[-1] < length:
        stem = np.pad(stem, ((0, 0), (0, length - stem.shape[-1])))
    return np.ascontiguousarray(stem[:, :length], dtype=np.float32)
