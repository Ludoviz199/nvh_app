from __future__ import annotations

import numpy as np


def my_stft_speed(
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

    L = len(x)
    R = n_window - n_overlap
    K = int(np.fix((L - n_overlap) / R))

    window = np.hanning(n_window)
    Aw = n_window / np.sum(window)

    stft_complex = np.zeros((K, n_window), dtype=complex)
    t_stft = np.zeros(K)
    s_stft = np.zeros(K)

    start = 0
    for ind in range(K):
        idx = slice(start, start + n_window)

        x_win = x[idx] * window
        stft_complex[ind, :] = (Aw / n_window) * np.fft.fft(x_win)

        t_stft[ind] = np.mean(time[idx])
        s_stft[ind] = np.mean(speed[idx])

        start += R

    n_freq = n_window // 2 - 1

    stft_complex = stft_complex[:, :n_freq]
    f_stft = np.arange(n_freq) * fs / n_window

    peak_hold = np.max(np.abs(stft_complex), axis=0)

    if rpm_sort == 0:
        order = np.argsort(s_stft)
        s_stft = s_stft[order]
        t_stft = t_stft[order]
        stft_complex = stft_complex[order, :]

    return {
        "STFT": stft_complex,
        "S": np.abs(stft_complex),
        "f": f_stft,
        "rpm_stft": s_stft,
        "t_stft": t_stft,
        "peak_hold": peak_hold,
    }


def build_stft_speed_map(
    signal_uniform: np.ndarray,
    time_uniform: np.ndarray,
    rpm_uniform: np.ndarray,
    fs: float,
    window_s: float,
    overlap: float,
    y_axis_mode: str = "rpm",
    unit: str | None = None,
) -> dict:
    if y_axis_mode not in {"rpm", "time"}:
        raise ValueError("y_axis_mode must be 'rpm' or 'time'.")

    n_window = int(round(window_s * fs))
    n_overlap = int(round(n_window * overlap))

    # my_stft_speed usa rpm_sort=0 per ordinare in velocità crescente.
    # Se asse Y = tempo, non ordiniamo.
    rpm_sort = 0 if y_axis_mode == "rpm" else 1

    out = my_stft_speed(
        x=signal_uniform,
        fs=fs,
        n_window=n_window,
        n_overlap=n_overlap,
        speed=rpm_uniform,
        rpm_sort=rpm_sort,
        time=time_uniform,
    )

    if y_axis_mode == "rpm":
        y_axis = out["rpm_stft"]
        y_label = "RPM"
    else:
        y_axis = out["t_stft"]
        y_label = "Time [s]"

    out["y_axis"] = y_axis
    out["y_axis_mode"] = y_axis_mode
    out["y_axis_label"] = y_label
    out["scaling"] = "rms_testlab_corrected"
    out["amplitude_label"] = f"RMS [{unit or 'input unit'}]"

    return out