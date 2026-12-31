"""MAT import settings shared by the import dialog and project reload."""

from __future__ import annotations

from math import isfinite
import re

from app.core.models.signals import MeasurementFile, SignalData
from app.workflows.signal_utils import infer_time_vector


def needs_original_fs(signal: SignalData) -> bool:
    return signal.fs is None and signal.time is None


def needs_mat_configuration(measurement: MeasurementFile) -> bool:
    return measurement.format_name == "mat" and any(
        needs_original_fs(sig) or not sig.unit for sig in measurement.signals.values()
    )


def parse_original_fs(value: str | float | None) -> float:
    try:
        fs = float(value)
    except (TypeError, ValueError):
        fs = 0.0
    if not isfinite(fs) or fs <= 0:
        raise ValueError("Enter the original sampling frequency in Hz as a positive, finite number.")
    return fs


def apply_mat_config(measurement: MeasurementFile, config: dict) -> None:
    """Fill missing fields only. Native clocks and units always take precedence."""
    missing = [sig for sig in measurement.signals.values() if needs_original_fs(sig)]
    if missing:
        fs = parse_original_fs(config.get("original_fs"))
        # A long acquisition may have many channels on the same clock.
        clocks = {}
        for sig in missing:
            if sig.n_samples not in clocks:
                clocks[sig.n_samples] = infer_time_vector(sig.n_samples, fs)
            sig.fs = fs
            sig.time = clocks[sig.n_samples]
            sig.metadata["fs_from_import"] = True

    units = config.get("units", {})
    for key, sig in measurement.signals.items():
        if not sig.unit and units.get(key):
            sig.unit = units[key].strip() or None


def is_pulse_channel(signal: SignalData) -> bool:
    return (signal.unit or "").lower() != "rpm" and bool(
        re.search(r"(?:^|[^a-z0-9])(?:trigger|ttl|pulse)(?:$|[^a-z0-9])", signal.name, re.I)
    )


def suggested_role(signal: SignalData) -> str:
    """Suggestions are editable and only applied after the user accepts the dialog."""
    unit = (signal.unit or "").lower()
    if unit in {"m/s^2", "m/s²", "m/s2", "g"}:
        return "acc"
    if unit == "pa":
        return "mic"
    if unit == "rpm":
        return "tacho"
    if unit in {"nm", "km/h", "m", "deg"}:
        return "other"

    name = signal.name.lower().strip()
    if is_pulse_channel(signal) or name.startswith(("rpm", "tacho", "speed_cnt", "drehzahl")):
        return "tacho"
    if name.startswith(("mic", "pa_")):
        return "mic"
    if name.startswith(("acc", "a_")) or re.match(r"(?:gear|mot|motor)[ _-]+[xyz]\b", name):
        return "acc"
    if name.startswith(("torque", "toruqe", "drehmoment")):
        return "other"
    return ""
