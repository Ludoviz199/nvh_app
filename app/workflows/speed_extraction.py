from __future__ import annotations

import numpy as np


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x.copy()
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(x, kernel, mode="same")


def speed_extraction_v1(
    signal: np.ndarray,
    fs: float,
    threshold: float,
    pulses_per_rev: float,
    edge: str = "rising",
    min_pulse_distance_s: float | None = None,
    smooth_window: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    TTL -> RPM con:
    - soglia
    - scelta fronte
    - debounce temporale
    - smoothing opzionale

    Returns
    -------
    rpm : np.ndarray
        RPM stimati ai tempi degli impulsi
    t_mid : np.ndarray
        Tempo associato agli RPM
    """
    x = np.asarray(signal).squeeze()

    if x.ndim != 1:
        raise ValueError("Signal must be 1D")
    if fs <= 0:
        raise ValueError("fs must be > 0")
    if pulses_per_rev <= 0:
        raise ValueError("pulses_per_rev must be > 0")
    if edge not in {"rising", "falling"}:
        raise ValueError("edge must be 'rising' or 'falling'")
    if smooth_window < 1:
        raise ValueError("smooth_window must be >= 1")

    x_bin = x >= threshold

    if edge == "rising":
        pulse_idx = np.where((~x_bin[:-1]) & (x_bin[1:]))[0] + 1
    else:
        pulse_idx = np.where((x_bin[:-1]) & (~x_bin[1:]))[0] + 1

    if len(pulse_idx) < 2:
        raise ValueError("Not enough pulses detected")

    if min_pulse_distance_s is not None and min_pulse_distance_s > 0:
        min_samples = int(round(min_pulse_distance_s * fs))
        filtered = [pulse_idx[0]]
        for idx in pulse_idx[1:]:
            if idx - filtered[-1] >= min_samples:
                filtered.append(idx)
        pulse_idx = np.asarray(filtered, dtype=int)

    if len(pulse_idx) < 2:
        raise ValueError("Not enough valid pulses after debounce")

    t_edges = pulse_idx / fs
    dt = np.diff(t_edges)

    valid = dt > 0
    if not np.any(valid):
        raise ValueError("Invalid pulse timing")

    dt = dt[valid]
    t_mid = t_edges[1:][valid]

    freq_hz = 1.0 / dt
    rev_per_sec = freq_hz / pulses_per_rev
    rpm = rev_per_sec * 60.0

    if smooth_window > 1:
        rpm = _moving_average(rpm, smooth_window)

    return rpm, t_mid