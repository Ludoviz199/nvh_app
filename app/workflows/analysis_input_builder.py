from __future__ import annotations

import numpy as np

from app.workflows.analysis_prep import collect_mapped_channels
from app.workflows.signal_utils import (
    crop_signal_to_time_window,
    resample_if_needed,
    resolve_signal_fs_and_time,
)
from app.workflows.speed_extraction import speed_extraction_v1
from app.workflows.timeline_utils import (
    build_uniform_timebase,
    interpolate_to_timebase,
)


def _extract_speed_from_config(dataset: dict, dataset_cfg: dict) -> dict:
    raw = dataset["raw"]
    speed_cfg = dataset_cfg.get("speed_source", {})

    signal_key = speed_cfg.get("signal_key")
    mode = speed_cfg.get("mode", "rpm_direct")
    fs_override = speed_cfg.get("fs_override")
    pulses_per_rev = speed_cfg.get("pulses_per_rev")
    ttl_threshold = speed_cfg.get("ttl_threshold")
    edge = speed_cfg.get("edge", "rising")
    min_pulse_distance_s = speed_cfg.get("min_pulse_distance_s")
    smooth_window = int(speed_cfg.get("smooth_window", 1))

    if not signal_key:
        raise ValueError("No speed source signal configured.")

    if signal_key not in raw.signals:
        raise ValueError(f"Speed source signal '{signal_key}' not found in dataset.")

    sig = raw.signals[signal_key]
    fs_speed, t_speed = resolve_signal_fs_and_time(sig, fs_override=fs_override)
    x_speed = np.asarray(sig.samples).squeeze()

    if mode == "rpm_direct":
        rpm = x_speed
        t_rpm = t_speed

    elif mode == "ttl_pulse":
        if pulses_per_rev is None:
            raise ValueError("TTL mode requires pulses_per_rev.")
        if ttl_threshold is None:
            raise ValueError("TTL mode requires ttl_threshold.")

        rpm, t_rpm = speed_extraction_v1(
            signal=x_speed,
            fs=fs_speed,
            threshold=float(ttl_threshold),
            pulses_per_rev=float(pulses_per_rev),
            edge=edge,
            min_pulse_distance_s=min_pulse_distance_s,
            smooth_window=smooth_window,
        )
    else:
        raise ValueError(f"Unsupported speed mode: {mode}")

    return {
        "signal_key": signal_key,
        "mode": mode,
        "fs_in": fs_speed,
        "samples": rpm,
        "time": t_rpm,
    }


def _prepare_single_channel(signal, target_fs: float, t_start: float | None, t_end: float | None) -> dict:
    fs_in, t_in = resolve_signal_fs_and_time(signal, fs_override=None)
    x_in = np.asarray(signal.samples).squeeze()

    x_crop, t_crop = crop_signal_to_time_window(x_in, t_in, t_start, t_end)
    x_out, t_out, fs_out = resample_if_needed(x_crop, fs_in, target_fs, time_in=t_crop)

    return {
        "signal": signal,
        "samples": x_out,
        "time": t_out,
        "fs": fs_out,
        "fs_original": fs_in,
        "name": getattr(signal, "name", ""),
        "unit": getattr(signal, "unit", None),
    }


def build_analysis_inputs(dataset: dict, dataset_cfg: dict) -> dict:
    """
    Costruisce gli input pronti per il processing numerico.
    """
    mapped = collect_mapped_channels(dataset)

    time_cfg = dataset_cfg.get("time_window", {})
    proc_cfg = dataset_cfg.get("processing", {})

    t_start = time_cfg.get("start_s")
    t_end = time_cfg.get("end_s")
    target_fs = float(proc_cfg["target_fs"])

    speed_raw = _extract_speed_from_config(dataset, dataset_cfg)

    speed_samples_crop, speed_time_crop = crop_signal_to_time_window(
        speed_raw["samples"],
        speed_raw["time"],
        t_start,
        t_end,
    )

    speed_samples_out, speed_time_out, speed_fs_out = resample_if_needed(
        speed_samples_crop,
        fs_in=speed_raw["fs_in"],
        target_fs=target_fs,
        time_in=speed_time_crop,
    )

    speed_out = {
        "signal_key": speed_raw["signal_key"],
        "mode": speed_raw["mode"],
        "samples": speed_samples_out,
        "time": speed_time_out,
        "fs": speed_fs_out,
        "fs_original": speed_raw["fs_in"],
    }

    acc_out = []
    for ch in mapped["acc"]:
        prepared = _prepare_single_channel(
            ch["signal"],
            target_fs=target_fs,
            t_start=t_start,
            t_end=t_end,
        )
        prepared["signal_key"] = ch["signal_key"]
        prepared["group"] = ch["group"]
        prepared["axis"] = ch["axis"]
        acc_out.append(prepared)

    mic_out = []
    for ch in mapped["mic"]:
        prepared = _prepare_single_channel(
            ch["signal"],
            target_fs=target_fs,
            t_start=t_start,
            t_end=t_end,
        )
        prepared["signal_key"] = ch["signal_key"]
        prepared["group"] = ch["group"]
        prepared["axis"] = ch["axis"]
        mic_out.append(prepared)

    other_out = []
    for ch in mapped["other"]:
        prepared = _prepare_single_channel(
            ch["signal"],
            target_fs=target_fs,
            t_start=t_start,
            t_end=t_end,
        )
        prepared["signal_key"] = ch["signal_key"]
        prepared["group"] = ch["group"]
        prepared["axis"] = ch["axis"]
        other_out.append(prepared)

    if t_start is None or t_end is None:
        raise ValueError("Uniform timeline requires explicit time window")

    t_uniform = build_uniform_timebase(
        t_start=t_start,
        t_end=t_end,
        fs=target_fs,
    )

    speed_uniform = interpolate_to_timebase(
        speed_out["time"],
        speed_out["samples"],
        t_uniform,
    )

    acc_uniform = []
    for ch in acc_out:
        y = interpolate_to_timebase(
            ch["time"],
            ch["samples"],
            t_uniform,
        )
        acc_uniform.append({
            **ch,
            "samples_uniform": y,
            "time_uniform": t_uniform,
        })

    mic_uniform = []
    for ch in mic_out:
        y = interpolate_to_timebase(
            ch["time"],
            ch["samples"],
            t_uniform,
        )
        mic_uniform.append({
            **ch,
            "samples_uniform": y,
            "time_uniform": t_uniform,
        })

    return {
        "dataset_id": dataset["id"],
        "dataset_name": dataset["name"],
        "time_uniform": t_uniform,
        "time_window": {
            "start_s": t_start,
            "end_s": t_end,
        },
        "processing": proc_cfg,
        "speed": {
            **speed_out,
            "samples_uniform": speed_uniform,
        },
        "acc": acc_uniform,
        "mic": mic_uniform,
        "other": other_out,
    }