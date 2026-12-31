"""Import VMGears text exports with a sensor map followed by tabular samples."""

from __future__ import annotations

from codecs import BOM_UTF8
from math import isfinite
from pathlib import Path
from typing import BinaryIO
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from app.core.models.signals import MeasurementFile, SignalData


_BEGIN = b"<VMG Text File Header Begin>"
_END = b"<VMG Text File Header End>"
_MAX_HEADER_BYTES = 1024 * 1024


def _read_header(stream: BinaryIO) -> ET.Element:
    # Stop at the marker, even when the XML and samples use different line endings.
    xml = bytearray()
    while True:
        line = stream.readline(_MAX_HEADER_BYTES - len(xml) + 1)
        if line.strip() == _END:
            break
        if not line or len(xml) + len(line) > _MAX_HEADER_BYTES:
            raise ValueError("VMGears header is incomplete or missing its end marker.")
        xml.extend(line)
    try:
        root = ET.fromstring(xml.strip())
    except ET.ParseError as exc:
        raise ValueError(f"Invalid VMGears XML header: {exc}") from exc
    header = root.find("data_header")
    if header is None:
        raise ValueError("VMGears header has no data_header element.")
    return header


def _positive_number(value: str | None, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    if not isfinite(number) or number <= 0:
        raise ValueError(f"VMGears {field} must be a positive, finite number.")
    return number


def _sensor_map(header: ET.Element) -> dict[int, dict]:
    sensors = {}
    for item in header.findall("sensor_mapping/item"):
        try:
            channel = int(item.attrib["channel"])
        except (KeyError, ValueError) as exc:
            raise ValueError("VMGears sensor has no valid channel number.") from exc
        if channel < 0 or channel in sensors:
            raise ValueError(f"Invalid or duplicate VMGears channel {channel}.")
        sensors[channel] = dict(item.attrib)
    if not sensors:
        raise ValueError("VMGears sensor mapping is empty.")
    return dict(sorted(sensors.items()))


def _channel_info(sensor: dict) -> tuple[str, str | None, str | None]:
    """Return mapping role, sample unit and transducer sensitivity unit."""
    kind = sensor.get("sensor_type", "").lower()
    subtype = sensor.get("vibration_type", "").lower()
    unit = sensor.get("unit", "").strip() or None
    if kind.startswith("trigger"):
        return "tacho", unit, None
    if kind.startswith("microphone") or subtype.startswith("microphone"):
        return "mic", unit or "Pa", "mV/Pa"
    if kind == "vibration" and (
        subtype in {"", "none"} or subtype.startswith("accel")
    ):
        return "acc", unit or "m/s^2", "mV/(m/s^2)"
    return "other", unit, None


def try_load_vmgears(path: Path) -> MeasurementFile | None:
    """Return None only for ordinary text files. Report corrupt VMG files explicitly."""
    with path.open("rb") as stream:
        if stream.readline(256).removeprefix(BOM_UTF8).strip() != _BEGIN:
            return None
        header = _read_header(stream)
        fs = _positive_number(header.get("sampling_frequency"), "sampling_frequency")
        sensors = _sensor_map(header)
        try:
            rows = int(header.attrib["rows_number"])
        except (KeyError, ValueError) as exc:
            raise ValueError("VMGears header has no valid rows_number.") from exc
        if rows < 2:
            raise ValueError("VMGears data must contain at least two samples per channel.")

        # No column names or time column. The first line after the marker is sample zero.
        try:
            frame = pd.read_csv(stream, sep="\t", header=None, dtype=np.float64)
        except ValueError as exc:
            raise ValueError(f"Invalid VMGears sample table: {exc}") from exc

    if frame.shape != (rows, len(sensors)):
        raise ValueError(
            f"VMGears header declares {rows} rows and {len(sensors)} channels, "
            f"but the table contains {frame.shape[0]} rows and {frame.shape[1]} columns."
        )
    time = np.arange(rows, dtype=float) / fs
    signals = {}
    for column, (channel, sensor) in enumerate(sensors.items()):
        key = f"Signal_{channel:02d}"
        samples = frame[column].to_numpy()
        if not np.isfinite(samples).all():
            raise ValueError(f"VMGears channel {channel} contains missing or non-finite samples.")
        role, unit, sensitivity_unit = _channel_info(sensor)
        # VMGears exports physical samples. Sensitivity describes the sensor only.
        metadata = {**sensor, "role": role}
        if sensitivity_unit and sensor.get("sensitivity"):
            metadata["sensitivity_unit"] = sensitivity_unit
        if role == "tacho" and sensor.get("trigger_pulses_per_revolution"):
            metadata["pulses_per_rev"] = _positive_number(
                sensor["trigger_pulses_per_revolution"], "trigger_pulses_per_revolution",
            )
        signals[key] = SignalData(
            name=sensor.get("name", "").strip() or key,
            samples=samples, time=time, fs=fs, unit=unit, metadata=metadata,
        )
    return MeasurementFile(
        source_path=path, format_name="vmgears", signals=signals,
        metadata={"data_header": dict(header.attrib)},
    )
