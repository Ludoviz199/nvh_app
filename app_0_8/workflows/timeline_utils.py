from __future__ import annotations

import numpy as np


def build_uniform_timebase(
    t_start: float,
    t_end: float,
    fs: float,
) -> np.ndarray:
    if t_end <= t_start:
        raise ValueError("t_end must be > t_start")

    n = int(np.floor((t_end - t_start) * fs))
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