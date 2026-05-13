from __future__ import annotations

from app.workflows.analysis_input_builder import build_analysis_inputs
from app.workflows.stft_analysis import build_frequency_rpm_map


def get_available_stft_channels(
    dataset: dict,
    dataset_cfg: dict,
    channel_type: str,
) -> list[dict]:
    inputs = build_analysis_inputs(dataset, dataset_cfg)

    if channel_type not in {"acc", "mic", "other"}:
        raise ValueError("channel_type must be 'acc', 'mic' or 'other'.")

    return inputs[channel_type]


def run_stft_for_channel(
    dataset: dict,
    dataset_cfg: dict,
    channel_type: str,
    channel_index: int,
) -> dict:
    inputs = build_analysis_inputs(dataset, dataset_cfg)

    channels = inputs[channel_type]
    if not channels:
        raise ValueError(f"No channels available for type '{channel_type}'.")
    if not (0 <= channel_index < len(channels)):
        raise IndexError("channel_index out of range.")

    ch = channels[channel_index]
    proc = inputs["processing"]

    if channel_type == "mic":
        scaling = "db_mic"
    else:
        scaling = "rms"

    out = build_frequency_rpm_map(
        signal_uniform=ch["samples_uniform"],
        time_uniform=ch["time_uniform"],
        rpm_uniform=inputs["speed"]["samples_uniform"],
        fs=proc["target_fs"],
        window_s=proc["dt"],
        overlap=proc["overlap"],
        scaling=scaling,
        unit=ch["unit"],
    )

    out["channel_info"] = {
        "signal_key": ch["signal_key"],
        "name": ch["name"],
        "unit": ch["unit"],
        "group": ch.get("group"),
        "axis": ch.get("axis"),
        "channel_type": channel_type,
        "channel_index": channel_index,
    }

    return out


def run_stft_for_all_channels(
    dataset: dict,
    dataset_cfg: dict,
    channel_type: str,
) -> list[dict]:
    inputs = build_analysis_inputs(dataset, dataset_cfg)
    channels = inputs[channel_type]

    results = []
    for idx in range(len(channels)):
        results.append(
            run_stft_for_channel(
                dataset=dataset,
                dataset_cfg=dataset_cfg,
                channel_type=channel_type,
                channel_index=idx,
            )
        )

    return results