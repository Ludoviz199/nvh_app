from __future__ import annotations

import numpy as np


def build_uniform_timebase(
    t_start: float,
    t_end: float,
    fs: float,
) -> np.ndarray:
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Target fs must be finite and positive.")
    if t_end <= t_start:
        raise ValueError("t_end must be > t_start")

    n = int(np.floor((t_end - t_start) * fs))
    if n < 1:
        raise ValueError("Time window is shorter than one sample at the target fs.")
    return t_start + np.arange(n) / fs


def interpolate_to_timebase(
    t_source: np.ndarray,
    y_source: np.ndarray,
    t_target: np.ndarray,
) -> np.ndarray:
    """
    Interpolazione lineare su nuova timeline
    """
    if len(t_source) < 2:
        raise ValueError("Source signal too short for interpolation")

    return np.interp(t_target, t_source, y_source)
