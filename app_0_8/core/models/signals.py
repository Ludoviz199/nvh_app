from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True)
class SignalData:
    name: str
    samples: np.ndarray
    time: np.ndarray | None = None
    fs: float | None = None
    unit: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.samples = np.asarray(self.samples).squeeze()
        if self.samples.ndim != 1:
            raise ValueError(f"Signal '{self.name}' must be 1D after squeeze.")
        if self.time is not None:
            self.time = np.asarray(self.time).squeeze()
            if self.time.ndim != 1:
                raise ValueError(f"Time vector for '{self.name}' must be 1D after squeeze.")
            if len(self.time) != len(self.samples):
                raise ValueError(
                    f"Time vector length ({len(self.time)}) does not match samples length "
                    f"({len(self.samples)}) for signal '{self.name}'."
                )
        if self.fs is not None:
            self.fs = float(self.fs)
            if self.fs <= 0:
                raise ValueError(f"Sampling frequency must be positive for '{self.name}'.")
        if self.unit is not None:
            self.unit = str(self.unit)

    @property
    def n_samples(self) -> int:
        return int(self.samples.shape[0])

    def inferred_fs_from_time(self) -> float | None:
        if self.time is None or len(self.time) < 2:
            return None
        dt = np.diff(self.time)
        dt_mean = float(np.mean(dt))
        if dt_mean <= 0:
            return None
        return 1.0 / dt_mean


@dataclass(slots=True)
class MeasurementFile:
    source_path: Path
    format_name: str
    signals: dict[str, SignalData]
    metadata: dict[str, Any] = field(default_factory=dict)

    def signal_keys(self) -> list[str]:
        return list(self.signals.keys())

    def get_signal(self, key: str) -> SignalData:
        if key not in self.signals:
            raise KeyError(f"Signal key '{key}' not found.")
        return self.signals[key]


@dataclass(slots=True)
class ChannelAssignment:
    signal_key: str
    role: str = ""
    group: str = ""
    axis: str = ""

    def as_dict(self) -> dict[str, str]:
        return {
            "signal_key": self.signal_key,
            "role": self.role,
            "group": self.group,
            "axis": self.axis,
        }


@dataclass(slots=True)
class LoadedDataset:
    dataset_id: str
    display_name: str
    raw: MeasurementFile
    assignments: dict[str, ChannelAssignment] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def ensure_assignment(self, signal_key: str) -> ChannelAssignment:
        if signal_key not in self.assignments:
            self.assignments[signal_key] = ChannelAssignment(signal_key=signal_key)
        return self.assignments[signal_key]

    def assigned_signals(self) -> list[ChannelAssignment]:
        return [a for a in self.assignments.values() if any([a.role, a.group, a.axis])]
