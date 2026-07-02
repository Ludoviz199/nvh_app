from __future__ import annotations

import numpy as np
from scipy.signal import stft


P_REF_MIC = 20e-6


def compute_stft_map(
    signal: np.ndarray,
    fs: float,
    window_s: float,
    overlap: float,
    window: str = "hann",
    detrend: str | None = None,
    scaling: str = "rms",
    unit: str | None = None,
) -> dict:
    x = np.asarray(signal).squeeze()

    if x.ndim != 1:
        raise ValueError("Signal must be 1D.")
    if fs <= 0:
        raise ValueError("fs must be > 0.")
    if window_s <= 0:
        raise ValueError("window_s must be > 0.")
    if not (0 <= overlap < 1):
        raise ValueError("overlap must be in [0, 1).")

    nperseg = int(round(window_s * fs))
    if nperseg < 8:
        raise ValueError("window_s too short for current fs.")

    noverlap = int(round(nperseg * overlap))
    if noverlap >= nperseg:
        raise ValueError("noverlap must be < nperseg.")

    f, t, Zxx = stft(
        x,
        fs=fs,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        detrend=detrend,
        boundary=None,
        padded=False,
    )

    rms = np.abs(Zxx) / np.sqrt(2.0)

    if scaling == "rms":
        S = rms
        amplitude_label = f"RMS [{unit or 'input unit'}]"
    elif scaling == "db_mic":
        S = 20.0 * np.log10(rms / P_REF_MIC + 1e-12)
        amplitude_label = "SPL [dB re 20 µPa]"
    else:
        raise ValueError("scaling must be 'rms' or 'db_mic'.")

    return {
        "f": f,
        "t": t,
        "Zxx": Zxx,
        "S": S,
        "scaling": scaling,
        "amplitude_label": amplitude_label,
    }


def rpm_trace_for_stft_frames(
    time_uniform: np.ndarray,
    rpm_uniform: np.ndarray,
    stft_times: np.ndarray,
) -> np.ndarray:
    if len(time_uniform) != len(rpm_uniform):
        raise ValueError("time_uniform and rpm_uniform must have same length.")
    if len(time_uniform) < 2:
        raise ValueError("Uniform timeline too short.")

    return np.interp(stft_times, time_uniform, rpm_uniform)


def build_frequency_rpm_map(
    signal_uniform: np.ndarray,
    time_uniform: np.ndarray,
    rpm_uniform: np.ndarray,
    fs: float,
    window_s: float,
    overlap: float,
    scaling: str,
    unit: str | None = None,
) -> dict:
    stft_out = compute_stft_map(
        signal=signal_uniform,
        fs=fs,
        window_s=window_s,
        overlap=overlap,
        scaling=scaling,
        unit=unit,
    )

    # scipy.stft restituisce tempi relativi a inizio segnale.
    # Noi li riportiamo al tempo assoluto della finestra.
    t_stft_abs = float(time_uniform[0]) + stft_out["t"]

    rpm_stft = rpm_trace_for_stft_frames(
        time_uniform=time_uniform,
        rpm_uniform=rpm_uniform,
        stft_times=t_stft_abs,
    )

    return {
        "f": stft_out["f"],
        "t_stft": t_stft_abs,
        "rpm_stft": rpm_stft,
        "S": stft_out["S"],
        "scaling": stft_out["scaling"],
        "amplitude_label": stft_out["amplitude_label"],
    }