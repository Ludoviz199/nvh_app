from __future__ import annotations

import numpy as np


P_REF = 20e-6


def _a_weighting_power(f: np.ndarray) -> np.ndarray:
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

    # Nel tuo MATLAB: A_lin = 10.^(A/10)
    return 10.0 ** (a_db / 10.0)


def _order_cut_core(
    x: np.ndarray,
    fs: float,
    n_window: int,
    n_overlap: int,
    rpm: np.ndarray,
    order: float,
    bandwidth_order: float,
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
    if order <= 0:
        raise ValueError("order must be > 0.")
    if bandwidth_order <= 0:
        raise ValueError("bandwidth_order must be > 0.")

    length = len(x)
    step = n_window - n_overlap
    n_segments = int(np.ceil((length - n_overlap) / step))

    window = np.hanning(n_window)
    aw = n_window / np.sum(window)

    f_raw = np.arange(0, n_window // 2) * fs / n_window

    rms_matrix = np.zeros((n_segments, n_window // 2))
    rms_matrix_2 = np.zeros((n_segments, n_window // 2))

    rpm_vector = np.zeros(n_segments)
    speed_hz_vector = np.zeros(n_segments)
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
        speed_hz_vector[ind] = rpm_vector[ind] / 60.0
        t_vector[ind] = np.mean(time[idx_start:idx_end])

        idx_start += step

    for ind in range(n_segments):
        f_min = speed_hz_vector[ind] * (order - bandwidth_order / 2.0)
        f_max = speed_hz_vector[ind] * (order + bandwidth_order / 2.0)

        f_index = (f_raw >= f_min) & (f_raw <= f_max)

        if not np.any(f_index):
            idx = int(np.argmin(np.abs(f_raw - speed_hz_vector[ind] * order)))
            f_index = np.zeros_like(f_raw, dtype=bool)
            f_index[idx] = True

        rms_matrix_2[ind, f_index] = rms_matrix[ind, f_index]

    return {
        "rms_matrix_selected": rms_matrix_2,
        "rpm_vector": rpm_vector,
        "speed_hz_vector": speed_hz_vector,
        "time_vector": t_vector,
        "frequency_vector": f_raw,
        "n_segments": n_segments,
    }


def order_cut_acc(
    x: np.ndarray,
    fs: float,
    n_window: int,
    n_overlap: int,
    rpm: np.ndarray,
    order: float,
    bandwidth_order: float,
    time: np.ndarray | None = None,
    unit: str | None = None,
) -> dict:
    core = _order_cut_core(
        x=x,
        fs=fs,
        n_window=n_window,
        n_overlap=n_overlap,
        rpm=rpm,
        order=order,
        bandwidth_order=bandwidth_order,
        time=time,
    )

    rms_matrix_2 = core["rms_matrix_selected"]

    # Come MATLAB:
    # OC_vector = 2 * sqrt(2 * sum(RMS_Matrix_2, 2)) / 2
    oc_vector = np.sqrt(2.0 * np.sum(rms_matrix_2, axis=1))

    return {
        **core,
        "order": order,
        "bandwidth_order": bandwidth_order,
        "oc_vector": oc_vector,
        "amplitude_label": f"RMS [{unit or 'input unit'}]",
        "scaling": "rms",
    }


def order_cut_mic_dba(
    x: np.ndarray,
    fs: float,
    n_window: int,
    n_overlap: int,
    rpm: np.ndarray,
    order: float,
    bandwidth_order: float,
    time: np.ndarray | None = None,
) -> dict:
    core = _order_cut_core(
        x=x,
        fs=fs,
        n_window=n_window,
        n_overlap=n_overlap,
        rpm=rpm,
        order=order,
        bandwidth_order=bandwidth_order,
        time=time,
    )

    rms_matrix_2 = core["rms_matrix_selected"]
    f_raw = core["frequency_vector"]

    p_rms = np.sqrt(2.0 * np.sum(rms_matrix_2, axis=1))

    a_power = _a_weighting_power(f_raw)
    rms_matrix_a = rms_matrix_2 * a_power[np.newaxis, :]
    p_rms_a = np.sqrt(2.0 * np.sum(rms_matrix_a, axis=1))

    oc_vector_dba = 20.0 * np.log10(p_rms_a / P_REF + np.finfo(float).eps)

    return {
        **core,
        "order": order,
        "bandwidth_order": bandwidth_order,
        "oc_vector": p_rms,
        "oc_vector_dba": oc_vector_dba,
        "amplitude_label": "Level [dB(A)]",
        "scaling": "dBA",
    }