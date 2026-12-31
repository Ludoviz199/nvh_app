from __future__ import annotations

from dataclasses import replace

import numpy as np

from app.core.models.signals import SignalData
from app.workflows.analysis_prep import collect_mapped_channels
from app.workflows.signal_utils import (
    crop_signal_to_time_window,
    infer_time_vector,
    resample_if_needed,
    resolve_signal_fs_and_time,
)
from app.workflows.speed_extraction import speed_extraction_v1
from app.workflows.timeline_utils import (
    build_uniform_timebase,
    interpolate_to_timebase,
)


def _can_readings(signal: SignalData) -> SignalData:
    """Keep the original message times when a table has empty cells between CAN readings."""
    present = ~np.isnan(signal.samples)
    if present.all():
        return signal
    if np.count_nonzero(present) < 2:
        raise ValueError("At least two CAN RPM readings are required.")

    time = signal.time
    if time is None and signal.fs is not None:
        time = infer_time_vector(len(signal.samples), signal.fs)
    # Infer the message rate from the retained times. An explicit override
    # applies to the actual readings, not to the rows of the whole table.
    return replace(
        signal,
        samples=signal.samples[present],
        time=time[present] if time is not None else None,
        fs=None,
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

    if not signal_key:
        raise ValueError("No speed source signal configured.")

    if signal_key not in raw.signals:
        raise ValueError(f"Speed source signal '{signal_key}' not found in dataset.")

    sig = raw.signals[signal_key]
    if mode == "rpm_can":
        sig = _can_readings(sig)
    fs_speed, t_speed = resolve_signal_fs_and_time(sig, fs_override=fs_override)
    t_speed = np.asarray(t_speed, dtype=float)
    x_speed = np.asarray(sig.samples).squeeze()

    if len(t_speed) < 2 or not np.isfinite(fs_speed) or fs_speed <= 0:
        raise ValueError("Speed signal needs at least two samples and a valid sampling rate.")
    if not np.isfinite(t_speed).all() or np.any(t_speed[1:] <= t_speed[:-1]):
        raise ValueError("Speed timestamps must be finite and strictly increasing.")

    if mode in {"rpm_direct", "rpm_can"}:
        if not np.isfinite(x_speed).all():
            raise ValueError("RPM signal contains missing or invalid values.")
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
            time=t_speed,
            threshold=float(ttl_threshold),
            pulses_per_rev=float(pulses_per_rev),
            edge=edge,
            min_pulse_distance_s=min_pulse_distance_s,
            smooth_window=int(speed_cfg.get("smooth_window", 1)),
        )
    else:
        raise ValueError(f"Unsupported speed mode: {mode}")

    return {
        "signal_key": signal_key,
        "mode": mode,
        "fs_in": fs_speed,
        "input_time": t_speed,
        "input_samples": x_speed,
        "samples": rpm,
        "time": t_rpm,
    }


def build_speed_inputs(dataset: dict, dataset_cfg: dict) -> dict:
    """Convert on the acquisition clock, then align RPM to the analysis clock."""
    window = dataset_cfg.get("time_window", {})
    start, end = window.get("start_s"), window.get("end_s")
    if start is None or end is None:
        raise ValueError("Uniform timeline requires an explicit time window.")
    target_fs = float(dataset_cfg["processing"]["target_fs"])
    source = _extract_speed_from_config(dataset, dataset_cfg)
    t_source = source["input_time"]
    # Check the sample instants, since the requested end is exclusive.
    # Independent RPM and acquisition clocks can differ by one input sample.
    # Hold the first RPM across that gap without shifting the original timestamps.
    period = 1.0 / source["fs_in"]
    earliest = t_source[0] - period if source["mode"] in {"rpm_direct", "rpm_can"} else t_source[0]
    stop = t_source[-1] + period
    t_uniform = build_uniform_timebase(start, end, target_fs)
    if start < earliest - 1e-9 or t_uniform[-1] >= stop:
        raise ValueError(
            "Choose a time window within the speed signal range "
            f"({t_source[0]:.6g} to {stop:.6g} s). Check Speed fs override."
        )

    # Keep both neighbours of the requested window. TTL estimates are spaced
    # by the detected edges, not by the acquisition sampling period.
    t_rpm = source["time"]
    if len(t_rpm) < 2 or t_rpm[-1] < start or t_rpm[0] >= end:
        raise ValueError("Insufficient RPM measurements for the selected time window.")
    rpm = interpolate_to_timebase(t_rpm, source["samples"], t_uniform)
    return {
        "source": source,
        "signal_key": source["signal_key"],
        "mode": source["mode"],
        "fs_original": source["fs_in"],
        "fs": target_fs,
        "time": t_uniform,
        "samples": rpm,
        "time_uniform": t_uniform,
        "samples_uniform": rpm,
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
    speed = build_speed_inputs(dataset, dataset_cfg)
    target_fs = speed["fs"]
    t_uniform = speed["time_uniform"]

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
        "speed": speed,
        "acc": acc_uniform,
        "mic": mic_uniform,
        "other": other_out,
    }
