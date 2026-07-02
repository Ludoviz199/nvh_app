from __future__ import annotations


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
    elif len(mapped["tacho"]) > 1:
        messages.append("More than one tacho channel mapped.")

    if len(mapped["acc"]) == 0 and len(mapped["mic"]) == 0:
        messages.append("No accelerometer or microphone channels mapped.")

    return messages
