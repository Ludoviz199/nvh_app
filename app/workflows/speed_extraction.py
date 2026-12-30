from __future__ import annotations

import numpy as np


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x.copy()
    # At the ends, average only measured intervals, without padding with zero RPM.
    kernel = np.ones(min(window, len(x)), dtype=float)
    count = np.convolve(np.ones_like(x), kernel, mode="same")
    return np.convolve(x, kernel, mode="same") / count


def speed_extraction_v1(
    signal: np.ndarray,
    fs: float,
    threshold: float,
    pulses_per_rev: float,
    edge: str = "rising",
    min_pulse_distance_s: float | None = None,
    smooth_window: int = 1,
    time: np.ndarray | None = None,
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
    t_rpm : np.ndarray
        Tempo del fronte che conclude ciascun intervallo misurato
    """
    x = np.asarray(signal).squeeze()

    if x.ndim != 1:
        raise ValueError("Signal must be 1D")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be > 0")
    if not np.isfinite(pulses_per_rev) or pulses_per_rev <= 0:
        raise ValueError("pulses_per_rev must be > 0")
    if not np.isfinite(threshold) or not np.isfinite(x).all():
        raise ValueError("TTL signal and threshold must be finite.")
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

    if time is None:
        t_edges = pulse_idx / fs
    else:
        time = np.asarray(time, dtype=float)
        if time.shape != x.shape:
            raise ValueError("TTL time and signal must have the same shape.")
        t_edges = time[pulse_idx]

    if min_pulse_distance_s is not None and min_pulse_distance_s > 0:
        filtered = [t_edges[0]]
        for timestamp in t_edges[1:]:
            next_allowed = filtered[-1] + min_pulse_distance_s
            if timestamp >= np.nextafter(next_allowed, -np.inf):
                filtered.append(timestamp)
        t_edges = np.asarray(filtered)

    if len(t_edges) < 2:
        raise ValueError("Not enough valid pulses after debounce")

    dt = np.diff(t_edges)
    if not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError("Invalid pulse timing")
    rpm = 60.0 / (dt * pulses_per_rev)

    if smooth_window > 1:
        rpm = _moving_average(rpm, smooth_window)

    return rpm, t_edges[1:]
