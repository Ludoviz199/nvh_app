from __future__ import annotations

from math import isfinite


def build_dataset_analysis_config(
    dataset_id: str,
    t_start: float | None,
    t_end: float | None,
    target_fs: float,
    dt: float,
    overlap: float,
    speed_signal_key: str | None,
    speed_mode: str,
    speed_fs_override: float | None,
    pulses_per_rev: float | None,
    ttl_threshold: float | None,
    ttl_edge: str,
    ttl_min_pulse_distance_s: float | None,
    ttl_smooth_window: int,
) -> dict:
    return {
        "dataset_id": dataset_id,
        "time_window": {
            "mode": "manual",
            "start_s": t_start,
            "end_s": t_end,
        },
        "processing": {
            "target_fs": target_fs,
            "dt": dt,
            "overlap": overlap,
        },
        "speed_source": {
            "signal_key": speed_signal_key,
            "mode": speed_mode,
            "fs_override": speed_fs_override,
            "pulses_per_rev": pulses_per_rev,
            "ttl_threshold": ttl_threshold,
            "edge": ttl_edge,
            "min_pulse_distance_s": ttl_min_pulse_distance_s,
            "smooth_window": ttl_smooth_window,
        },
    }


def validate_manual_time_window(t_start: float | None, t_end: float | None) -> list[str]:
    errors: list[str] = []

    if t_start is None or t_end is None:
        errors.append("Manual time window requires both start and end.")
        return errors

    if not isfinite(t_start) or not isfinite(t_end):
        return ["Start and end time must be finite."]
    if t_end <= t_start:
        errors.append("End time must be greater than start time.")

    if t_start < 0:
        errors.append("Start time must be >= 0.")

    return errors


def validate_speed_source_config(
    *,
    speed_signal_key: str | None,
    speed_mode: str,
    speed_fs_override: float | None,
    pulses_per_rev: float | None,
    ttl_threshold: float | None,
    ttl_edge: str,
    ttl_min_pulse_distance_s: float | None,
    ttl_smooth_window: int,
) -> list[str]:
    errors: list[str] = []

    if not speed_signal_key:
        errors.append("Speed source signal must be selected.")

    if speed_mode not in {"rpm_direct", "rpm_can", "ttl_pulse"}:
        errors.append("Choose RPM direct, RPM (CAN) or TTL pulse.")

    if speed_fs_override is not None and (not isfinite(speed_fs_override) or speed_fs_override <= 0):
        errors.append("Speed fs override must be > 0.")

    if speed_mode == "ttl_pulse":
        if pulses_per_rev is None:
            errors.append("TTL mode requires pulses per rev.")
        elif not isfinite(pulses_per_rev) or pulses_per_rev <= 0:
            errors.append("Pulses per rev must be > 0.")

        if ttl_threshold is None or not isfinite(ttl_threshold):
            errors.append("TTL mode requires a finite threshold.")

        if ttl_edge not in {"rising", "falling"}:
            errors.append("TTL edge must be 'rising' or 'falling'.")

        if ttl_min_pulse_distance_s is not None and (
            not isfinite(ttl_min_pulse_distance_s) or ttl_min_pulse_distance_s < 0
        ):
            errors.append("TTL minimum pulse distance must be >= 0.")

        if ttl_smooth_window < 1:
            errors.append("TTL smooth window must be >= 1.")

    return errors
