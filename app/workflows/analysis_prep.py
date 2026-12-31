from __future__ import annotations

from app.core.models.signals import SignalData
from app.workflows.speed_extraction import speed_extraction_v1


def suggested_trigger_window(signal: SignalData, threshold: float) -> tuple[float, float] | None:
    """Limit the initial window to measured pulse intervals, leaving the full signal intact."""
    ppr = signal.metadata.get("pulses_per_rev")
    if not ppr or signal.fs is None:
        return None
    try:
        _, times = speed_extraction_v1(
            signal.samples, signal.fs, threshold, ppr, time=signal.time,
        )
    except ValueError:
        # A different threshold or edge may be needed. Keep manual settings available.
        return None
    if len(times) < 2:
        return None
    return float(times[0]), float(times[-1])


def collect_mapped_channels(dataset: dict) -> dict:
    """
    Legge il mapping del dataset e restituisce solo i canali attivi.
    Un canale è attivo se ha almeno il campo 'role' valorizzato.
    """
    raw = dataset["raw"]
    assignments = dataset.get("assignments", {})

    result = {
        "tacho": [],
        "acc": [],
        "mic": [],
        "other": [],
    }

    for signal_key, assignment in assignments.items():
        role = (assignment.get("role") or "").strip()
        group = (assignment.get("group") or "").strip()
        axis = (assignment.get("axis") or "").strip()

        if not role:
            continue

        if signal_key not in raw.signals:
            continue

        sig = raw.signals[signal_key]

        channel_info = {
            "signal_key": signal_key,
            "signal": sig,
            "name": getattr(sig, "name", signal_key),
            "unit": getattr(sig, "unit", None),
            "fs": getattr(sig, "fs", None),
            "group": group,
            "axis": axis,
        }

        if role not in result:
            result["other"].append(channel_info)
        else:
            result[role].append(channel_info)

    return result


def validate_analysis_inputs(dataset: dict) -> list[str]:
    """
    Validazione minima del dataset per il processing.
    """
    mapped = collect_mapped_channels(dataset)
    messages: list[str] = []

    if len(mapped["tacho"]) == 0:
        messages.append("Missing tacho channel.")

    if len(mapped["acc"]) == 0 and len(mapped["mic"]) == 0:
        messages.append("No accelerometer or microphone channels mapped.")

    return messages
