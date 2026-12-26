"""Beat and downbeat detection with Beat This!."""

from __future__ import annotations

import numpy as np

from .audio import to_mono
from .separate import pick_torch_device


def detect_beats(
    audio: np.ndarray, sample_rate: int, device: str = "auto"
) -> tuple[np.ndarray, np.ndarray]:
    """Beat and downbeat times of a song, in seconds."""
    import torch
    from beat_this.inference import Audio2Beats

    tracker = Audio2Beats(checkpoint_path="final0", device=pick_torch_device(device), dbn=False)
    with torch.inference_mode():
        beats, downbeats = tracker(to_mono(audio), sample_rate)
    del tracker
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.asarray(beats, dtype=np.float64), np.asarray(downbeats, dtype=np.float64)
