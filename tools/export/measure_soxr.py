"""Measure the low-pass filter of the SoX resampler, for `crates/melokopi/src/resample.rs`.

    uv run python tools/export/measure_soxr.py

The models were trained on recordings resampled with soxr, and the beat tracker looks at
frequencies right up to the edge of the resampler's pass band. MeloKopi's own resampler is a
Kaiser-windowed sinc filter, and this script finds the three numbers that make it the filter
soxr applies when it halves the sample rate: where the filter has let half of the amplitude
go (CUTOFF), how wide its transition band is (TRANSITION) and how deep its stop band lies
(ATTENUATION_DB).

soxr is only measured here, from the outside: an impulse goes in, and what comes out is its
filter. None of its code is used.
"""

from __future__ import annotations

import numpy as np
import soxr

SPAN = 1200  # input samples each way; the filter is shorter than that


def impulse_response() -> np.ndarray:
    """The filter soxr applies before it drops every second sample."""
    size, centre = 1 << 15, 1 << 14
    taps = np.zeros(size)
    for offset in (0, 1):
        signal = np.zeros(size)
        signal[centre + offset] = 1.0
        # Output sample m is the filter at lag 2 m - (centre + offset).
        taps[offset::2] = np.roll(soxr.resample(signal, 44100, 22050), -offset)
    return taps[centre - SPAN : centre + SPAN + 1]


def kaiser_sinc(cutoff: float, beta: float, reach: float) -> np.ndarray:
    """A sinc low-pass with `cutoff` in cycles per sample under a Kaiser window."""
    lag = np.arange(-SPAN, SPAN + 1, dtype=float)
    inside = np.clip(1.0 - (lag / reach) ** 2, 0.0, 1.0)
    window = np.where(np.abs(lag) < reach, np.i0(beta * np.sqrt(inside)) / np.i0(beta), 0.0)
    return 2.0 * cutoff * np.sinc(2.0 * cutoff * lag) * window


def main() -> None:
    target = impulse_response()
    # The value at lag 0 of such a filter is twice its cutoff.
    cutoff = target[SPAN] / 2.0
    best = (np.inf, 0.0, 0.0)
    for beta in np.arange(8.0, 16.01, 0.125):
        for reach in np.arange(120.0, 260.01, 2.0):
            error = np.abs(kaiser_sinc(cutoff, beta, reach) - target).max()
            best = min(best, (error, beta, reach))
    error, beta, reach = best

    lower_nyquist = 0.25  # of the input rate, when the rate is halved
    attenuation = beta / 0.1102 + 8.7
    # The resampler rounds its length up, to a reach of taps / 2 + 1. Aim for the middle of
    # the lengths that give the fitted reach.
    taps = 2.0 * (reach - 1.0) - 0.5
    transition = (attenuation - 7.95) / (2.285 * 2.0 * np.pi * taps * lower_nyquist)
    print(f"largest difference between the fitted filter and soxr: {error:.1e}")
    print(f"CUTOFF         = {cutoff / lower_nyquist:.5f}  (of the lower Nyquist frequency)")
    print(f"TRANSITION     = {transition:.4f}  (reach {reach:.0f} input samples)")
    print(f"ATTENUATION_DB = {attenuation:.1f}  (Kaiser beta {beta:.3f})")


if __name__ == "__main__":
    main()
