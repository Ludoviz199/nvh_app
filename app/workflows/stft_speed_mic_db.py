from __future__ import annotations

import numpy as np


P_REF = 20e-6


def a_weighting_linear(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, dtype=float)

    ra = (
        (12194.0**2 * f**4)
        / (
            (f**2 + 20.6**2)
            * np.sqrt((f**2 + 107.7**2) * (f**2 + 737.9**2))
            * (f**2 + 12194.0**2)
        )
    )

    a_db = 20.0 * np.log10(ra + np.finfo(float).eps) + 2.0
    return 10.0 ** (a_db / 20.0)


def my_stft_speed_mic_db(
    x: np.ndarray,
    fs: float,
    n_window: int,
    n_overlap: int,
    speed: np.ndarray,
    rpm_sort: int = 1,
    time: np.ndarray | None = None,
) -> dict:
    x = np.asarray(x).squeeze()
    speed = np.asarray(speed).squeeze()

    if time is None:
        time = np.arange(len(x)) / fs
    else:
        time = np.asarray(time).squeeze()

    if len(x) != len(speed):
        raise ValueError("x and speed must have the same length.")
    if len(x) != len(time):
        raise ValueError("x and time must have the same length.")
    if n_window <= 0:
        raise ValueError("n_window must be > 0.")
    if n_overlap < 0:
        raise ValueError("n_overlap must be >= 0.")
    if n_overlap >= n_window:
        raise ValueError("n_overlap must be < n_window.")
    if len(x) < n_window:
        raise ValueError("Signal length is shorter than STFT window.")

    length = len(x)
    step = n_window - n_overlap
    n_segments = int(np.fix((length - n_overlap) / step))

    window = np.hanning(n_window)
    aw = n_window / np.sum(window)

    stft_tmp = np.zeros((n_segments, n_window), dtype=complex)
    t_stft = np.zeros(n_segments)
    rpm_stft = np.zeros(n_segments)

    start = 0
    for ind in range(n_segments):
        idx = slice(start, start + n_window)

        x_win = x[idx] * window
        stft_tmp[ind, :] = (aw / n_window) * np.fft.fft(x_win)

        t_stft[ind] = np.mean(time[idx])
        rpm_stft[ind] = np.mean(speed[idx])

        start += step

    n_freq = n_window // 2 - 1

    stft_tmp = stft_tmp[:, :n_freq]
    f_stft = np.arange(n_freq) * fs / n_window

    stft_pa = np.abs(stft_tmp)

    a_lin = a_weighting_linear(f_stft)
    stft_a_weighted = stft_pa * a_lin[np.newaxis, :]

    stft_dba = 20.0 * np.log10(stft_a_weighted / P_REF + np.finfo(float).eps)

    peak_hold_pa = np.max(stft_pa, axis=0)
    peak_hold_dba = np.max(stft_dba, axis=0)

    if rpm_sort == 0:
        order = np.argsort(rpm_stft)
        rpm_stft = rpm_stft[order]
        t_stft = t_stft[order]
        stft_pa = stft_pa[order, :]
        stft_dba = stft_dba[order, :]

    return {
        "STFT_Pa": stft_pa,
        "STFT_dBA": stft_dba,
        "S": stft_dba,
        "f": f_stft,
        "rpm_stft": rpm_stft,
        "t_stft": t_stft,
        "peak_hold_pa": peak_hold_pa,
        "peak_hold_dba": peak_hold_dba,
        "scaling": "dBA",
        "amplitude_label": "Level [dB(A)]",
    }


def build_stft_speed_mic_db_map(
    signal_uniform: np.ndarray,
    time_uniform: np.ndarray,
    rpm_uniform: np.ndarray,
    fs: float,
    window_s: float,
    overlap: float,
    y_axis_mode: str = "rpm",
) -> dict:
    if y_axis_mode not in {"rpm", "time"}:
        raise ValueError("y_axis_mode must be 'rpm' or 'time'.")

    n_window = int(round(window_s * fs))
    n_overlap = int(round(n_window * overlap))

    rpm_sort = 0 if y_axis_mode == "rpm" else 1

    out = my_stft_speed_mic_db(
        x=signal_uniform,
        fs=fs,
        n_window=n_window,
        n_overlap=n_overlap,
        speed=rpm_uniform,
        rpm_sort=rpm_sort,
        time=time_uniform,
    )

    if y_axis_mode == "rpm":
        out["y_axis"] = out["rpm_stft"]
        out["y_axis_label"] = "RPM"
    else:
        out["y_axis"] = out["t_stft"]
        out["y_axis_label"] = "Time [s]"

    out["y_axis_mode"] = y_axis_mode

    return out