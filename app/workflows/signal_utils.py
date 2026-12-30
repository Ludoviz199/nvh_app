from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly


def infer_time_vector(n_samples: int, fs: float) -> np.ndarray:
    return np.arange(n_samples) / fs


def resolve_signal_fs_and_time(signal, fs_override: float | None = None) -> tuple[float, np.ndarray]:
    """
    Restituisce fs e time coerenti per un segnale.
    Priorità:
    1. fs_override
    2. signal.fs
    3. fs inferita da signal.time
    """
    if fs_override is not None:
        fs = float(fs_override)
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("Speed fs override must be finite and positive.")
        source_time = getattr(signal, "time", None)
        start = float(source_time[0]) if source_time is not None else 0.0
        return fs, start + infer_time_vector(len(signal.samples), fs)

    sig_fs = getattr(signal, "fs", None)
    sig_time = getattr(signal, "time", None)

    if sig_fs is not None:
        fs = float(sig_fs)
        if sig_time is not None:
            return fs, np.asarray(sig_time).squeeze()
        return fs, infer_time_vector(len(signal.samples), fs)

    if sig_time is not None:
        time = np.asarray(sig_time).squeeze()
        if len(time) < 2:
            raise ValueError("Time vector exists but is too short to infer fs.")
        dt = float(np.mean(np.diff(time)))
        if dt <= 0:
            raise ValueError("Invalid time vector: non-positive dt.")
        fs = 1.0 / dt
        return fs, time

    raise ValueError("Signal has neither fs nor time, and no fs_override was provided.")


def crop_signal_to_time_window(
    samples: np.ndarray,
    time: np.ndarray,
    t_start: float | None,
    t_end: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    if t_start is None or t_end is None:
        return samples, time

    mask = (time >= t_start) & (time <= t_end)
    if not np.any(mask):
        raise ValueError("Selected time window does not contain any samples.")

    return samples[mask], time[mask]


def resample_if_needed(
    samples: np.ndarray,
    fs_in: float,
    target_fs: float,
    time_in: np.ndarray | None = None,
    atol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, float]:

    if time_in is None:
        time_in = infer_time_vector(len(samples), fs_in)
    else:
        time_in = np.asarray(time_in).squeeze()

    t0 = float(time_in[0])

    if abs(fs_in - target_fs) <= atol:
        return samples, time_in, fs_in

    from fractions import Fraction
    ratio = target_fs / fs_in
    frac = Fraction(ratio).limit_denominator(1000)
    up, down = frac.numerator, frac.denominator

    y = resample_poly(samples, up, down)

    # IMPORTANTISSIMO: mantieni offset temporale originale
    t = t0 + np.arange(len(y)) / target_fs

    return y, t, target_fs


def ttl_to_rpm(
    ttl_signal: np.ndarray,
    fs: float,
    threshold: float,
    pulses_per_rev: float,
    edge: str = "rising",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Converte un segnale TTL in RPM istantanei stimati sugli impulsi.

    Restituisce:
    - rpm vector campionato ai tempi degli impulsi validi
    - time vector corrispondente

    Nota:
    questa è una stima pulse-to-pulse semplice, ottima come primo step.
    """
    x = np.asarray(ttl_signal).squeeze()
    if x.ndim != 1:
        raise ValueError("TTL signal must be 1D.")

    if pulses_per_rev <= 0:
        raise ValueError("pulses_per_rev must be > 0.")

    if edge not in {"rising", "falling"}:
        raise ValueError("edge must be 'rising' or 'falling'.")

    above = x >= threshold

    if edge == "rising":
        pulse_idx = np.where((~above[:-1]) & (above[1:]))[0] + 1
    else:
        pulse_idx = np.where((above[:-1]) & (~above[1:]))[0] + 1

    if len(pulse_idx) < 2:
        raise ValueError("Not enough TTL pulses detected to estimate RPM.")

    pulse_times = pulse_idx / fs
    dt = np.diff(pulse_times)

    valid = dt > 0
    if not np.any(valid):
        raise ValueError("Invalid TTL pulse timing.")

    pulse_times_mid = pulse_times[1:][valid]
    pulse_freq_hz = 1.0 / dt[valid]
    rev_per_sec = pulse_freq_hz / pulses_per_rev
    rpm = rev_per_sec * 60.0

    return rpm, pulse_times_mid
