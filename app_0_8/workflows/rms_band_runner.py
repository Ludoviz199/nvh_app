from __future__ import annotations

from app.workflows.analysis_input_builder import build_analysis_inputs
from app.workflows.rms_band import rms_band_linear, rms_band_mic_dba


def parse_rms_bands(text: str) -> list[tuple[float, float]]:
    """
    Formato supportato:
    0-1000, 0-2500, 0-6400
    """
    bands: list[tuple[float, float]] = []

    for item in text.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue

        if "-" not in item:
            raise ValueError(f"Invalid RMS band '{item}'. Expected format fmin-fmax.")

        left, right = item.split("-", 1)

        fmin = float(left.strip())
        fmax = float(right.strip())

        if fmin < 0:
            raise ValueError("RMS band fmin must be >= 0.")
        if fmax <= fmin:
            raise ValueError("RMS band fmax must be > fmin.")

        bands.append((fmin, fmax))

    if not bands:
        raise ValueError("No valid RMS bands provided.")

    return bands


def run_rms_bands_for_channel(
    dataset: dict,
    dataset_cfg: dict,
    channel_type: str,
    channel_index: int,
    bands: list[tuple[float, float]],
) -> dict:
    inputs = build_analysis_inputs(dataset, dataset_cfg)

    if channel_type not in {"acc", "mic", "other"}:
        raise ValueError("channel_type must be 'acc', 'mic' or 'other'.")

    channels = inputs[channel_type]
    if not channels:
        raise ValueError(f"No channels available for type '{channel_type}'.")
    if not (0 <= channel_index < len(channels)):
        raise IndexError("channel_index out of range.")

    ch = channels[channel_index]
    proc = inputs["processing"]

    fs = proc["target_fs"]
    n_window = int(round(proc["dt"] * fs))
    n_overlap = int(round(n_window * proc["overlap"]))

    results = []

    for fmin, fmax in bands:
        if channel_type == "mic":
            out = rms_band_mic_dba(
                x=ch["samples_uniform"],
                fs=fs,
                n_window=n_window,
                n_overlap=n_overlap,
                fmin=fmin,
                fmax=fmax,
                rpm=inputs["speed"]["samples_uniform"],
                time=ch["time_uniform"],
            )
        else:
            out = rms_band_linear(
                x=ch["samples_uniform"],
                fs=fs,
                n_window=n_window,
                n_overlap=n_overlap,
                fmin=fmin,
                fmax=fmax,
                rpm=inputs["speed"]["samples_uniform"],
                time=ch["time_uniform"],
                unit=ch["unit"],
            )

        results.append(
            {
                "fmin": fmin,
                "fmax": fmax,
                "x_rpm": out["rpm_vector"],
                "x_time": out["time_vector"],
                "y": out["y"],
                "amplitude_label": out["amplitude_label"],
                "scaling": out["scaling"],
            }
        )

    return {
        "channel_info": {
            "signal_key": ch["signal_key"],
            "name": ch["name"],
            "unit": ch["unit"],
            "group": ch.get("group"),
            "axis": ch.get("axis"),
            "channel_type": channel_type,
            "channel_index": channel_index,
        },
        "bands": results,
    }


def run_rms_bands_for_all_channels(
    dataset: dict,
    dataset_cfg: dict,
    channel_type: str,
    bands: list[tuple[float, float]],
) -> list[dict]:
    inputs = build_analysis_inputs(dataset, dataset_cfg)
    channels = inputs[channel_type]

    outputs = []

    for idx in range(len(channels)):
        outputs.append(
            run_rms_bands_for_channel(
                dataset=dataset,
                dataset_cfg=dataset_cfg,
                channel_type=channel_type,
                channel_index=idx,
                bands=bands,
            )
        )

    return outputs