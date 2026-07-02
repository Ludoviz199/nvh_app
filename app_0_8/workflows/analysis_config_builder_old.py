from __future__ import annotations


def build_dataset_analysis_config(
    dataset_id: str,
    t_start: float | None,
    t_end: float | None,
    target_fs: float,
    dt: float,
    overlap: float,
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
    }


def validate_manual_time_window(t_start: float | None, t_end: float | None) -> list[str]:
    errors: list[str] = []

    if t_start is None or t_end is None:
        errors.append("Manual time window requires both start and end.")
        return errors

    if t_end <= t_start:
        errors.append("End time must be greater than start time.")

    if t_start < 0:
        errors.append("Start time must be >= 0.")

    return errors