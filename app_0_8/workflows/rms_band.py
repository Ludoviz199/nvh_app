from __future__ import annotations

import numpy as np


P_REF = 20e-6


def _a_weighting_db(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, dtype=float)
    f = np.maximum(f, 1e-10)

    ra = (
        (12200.0**2 * f**4)
        / (
            (f**2 + 20.6**2)
            * np.sqrt((f**2 + 107.7**2) * (f**2 + 737.9**2))
            * (f**2 + 12200.0**2)
        )
    )

    return 20.0 * np.log10(ra) + 2.0


def _rms_band_core(
    x: np.ndarray,
    fs: float,
    n_window: int,
    n_overlap: int,
    fmin: float,
    fmax: float,
    rpm: np.ndarray,
    time: np.ndarray | None = None,
) -> dict:
    x = np.asarray(x).squeeze()
    rpm = np.asarray(rpm).squeeze()

    if time is None:
        time = np.arange(len(x)) / fs
    else:
        time = np.asarray(time).squeeze()

    if len(x) != len(rpm):
        raise ValueError("x and rpm must have the same length.")
    if len(x) != len(time):
        raise ValueError("x and time must have the same length.")
    if fs <= 0:
        raise ValueError("fs must be > 0.")
    if n_window <= 0:
        raise ValueError("n_window must be > 0.")
    if n_overlap < 0:
        raise ValueError("n_overlap must be >= 0.")
    if n_overlap >= n_window:
        raise ValueError("n_overlap must be < n_window.")
    if fmin < 0:
        raise ValueError("fmin must be >= 0.")
    if fmax <= fmin:
        raise ValueError("fmax must be > fmin.")

    length = len(x)
    step = n_window - n_overlap
    n_segments = int(np.ceil((length - n_overlap) / step))

    window = np.hanning(n_window)
    aw = n_window / np.sum(window)

    f_raw = np.arange(0, n_window // 2) * fs / n_window
    f_index = (f_raw >= fmin) & (f_raw <= fmax)

    rms_matrix = np.zeros((n_segments, n_window // 2))
    rms_matrix_2 = np.zeros((n_segments, n_window // 2))
    rpm_vector = np.zeros(n_segments)
    t_vector = np.zeros(n_segments)

    idx_start = 0

    for ind in range(n_segments):
        idx_end = min(idx_start + n_window, length)

        x_win = np.zeros(n_window)
        segment = x[idx_start:idx_end]
        x_win[: len(segment)] = segment

        x_win = x_win * window
        fft_win = np.fft.fft(x_win)

        rms_matrix[ind, :] = (aw**2 / n_window**2) * np.abs(fft_win[: n_window // 2]) ** 2

        rpm_vector[ind] = np.mean(rpm[idx_start:idx_end])
        t_vector[ind] = np.mean(time[idx_start:idx_end])

        idx_start += step

    rms_matrix_2[:, f_index] = rms_matrix[:, f_index]

    rms_vector = np.sqrt(2.0 * np.sum(rms_matrix_2, axis=1))

    return {
        "rms_vector": rms_vector,
        "rms_matrix_selected": rms_matrix_2,
        "rpm_vector": rpm_vector,
        "time_vector": t_vector,
        "frequency_vector": f_raw,
        "fmin": fmin,
        "fmax": fmax,
        "n_segments": n_segments,
    }


def rms_band_linear(
    x: np.ndarray,
    fs: float,
    n_window: int,
    n_overlap: int,
    fmin: float,
    fmax: float,
    rpm: np.ndarray,
    time: np.ndarray | None = None,
    unit: str | None = None,
) -> dict:
    out = _rms_band_core(
        x=x,
        fs=fs,
        n_window=n_window,
        n_overlap=n_overlap,
        fmin=fmin,
        fmax=fmax,
        rpm=rpm,
        time=time,
    )

    out["y"] = out["rms_vector"]
    out["scaling"] = "rms"
    out["amplitude_label"] = f"RMS [{unit or 'input unit'}]"

    return out


def rms_band_mic_dba(
    x: np.ndarray,
    fs: float,
    n_window: int,
    n_overlap: int,
    fmin: float,
    fmax: float,
    rpm: np.ndarray,
    time: np.ndarray | None = None,
) -> dict:
    out = _rms_band_core(
        x=x,
        fs=fs,
        n_window=n_window,
        n_overlap=n_overlap,
        fmin=fmin,
        fmax=fmax,
        rpm=rpm,
        time=time,
    )

    f_raw = out["frequency_vector"]
    rms_matrix_2 = out["rms_matrix_selected"]

    a_db = _a_weighting_db(f_raw)
    a_lin = 10.0 ** (a_db / 20.0)

    f_index = (f_raw >= fmin) & (f_raw <= fmax)

    a_gain = np.ones_like(f_raw)
    a_gain[f_index] = a_lin[f_index]

    rms_matrix_a = rms_matrix_2 * (a_gain[np.newaxis, :] ** 2)
    rms_vector_pa = out["rms_vector"]
    rms_vector_dba = 20.0 * np.log10(np.sqrt(2.0 * np.sum(rms_matrix_a, axis=1)) / P_REF + np.finfo(float).eps)

    out["rms_vector_pa"] = rms_vector_pa
    out["rms_vector_dba"] = rms_vector_dba
    out["y"] = rms_vector_dba
    out["scaling"] = "dBA"
    out["amplitude_label"] = "Level [dB(A)]"

    return out