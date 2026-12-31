from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

from app.core.io.base import BaseLoader
from app.core.io.loaders_utils import normalize_signal
from app.core.models.signals import MeasurementFile, SignalData


class MatLoader(BaseLoader):
    format_name = "mat"
    extensions = (".mat",)

    def load(self, path: Path) -> MeasurementFile:
        raw = loadmat(path, squeeze_me=True, struct_as_record=False)
        signals: dict[str, SignalData] = {}
        extra_metadata: dict[str, Any] = {}
        for key, value in raw.items():
            if key.startswith("__"):
                continue
            if key.startswith("Signal_"):
                signal_obj = self._parse_signal_object(key, value)
                if signal_obj is not None:
                    signals[key] = signal_obj
            elif isinstance(value, (str, int, float, np.ndarray)):
                extra_metadata[key] = value

        # Prefer the existing channel structures if both layouts are present.
        layout = "Signal_*"
        if not signals and "Obj" in raw:
            signals = self._parse_obj(raw["Obj"])
            layout = "Obj"
        if not signals:
            raise ValueError(
                f"{path.name} contains no supported Signal_* structures or numeric Obj channels."
            )
        extra_metadata["mat_layout"] = layout
        return MeasurementFile(path, self.format_name, signals, extra_metadata)

    @staticmethod
    def _parse_obj(obj: Any) -> dict[str, SignalData]:
        """Read named vectors from a scalar MATLAB struct, without guessing a clock."""
        signals = {}
        fs = getattr(obj, "fs", None)
        time = getattr(obj, "time", None)
        if fs is not None and (not np.isscalar(fs) or not np.isfinite(float(fs)) or float(fs) <= 0):
            raise ValueError("Obj.fs must be a positive, finite sampling frequency.")
        if time is not None:
            time = np.asarray(time, dtype=float)
            if time.ndim != 1 or not np.isfinite(time).all() or np.any(time[1:] <= time[:-1]):
                raise ValueError("Obj.time must be a strictly increasing time vector.")

        for key in getattr(obj, "_fieldnames", ()):
            if key in {"fs", "time"}:
                continue
            samples = np.asarray(getattr(obj, key))
            if samples.ndim != 1 or samples.size < 2 or samples.dtype.kind not in "iufb":
                continue
            signals[key] = normalize_signal(key=key, name=key, samples=samples, time=time, fs=fs)
        return signals

    def _parse_signal_object(self, key: str, value: Any) -> SignalData | None:
        samples = getattr(value, "signal", None)
        if samples is None:
            return None
        name = getattr(value, "name", key)
        time = getattr(value, "time", None)
        fs = getattr(value, "fs", None)
        unit = getattr(value, "unit", None)
        if time is not None and np.size(time) == 0:
            time = None
        if fs is not None and np.size(fs) == 0:
            fs = None
        if unit is not None:
            unit = (str(unit).strip() or None) if np.size(unit) else None
        metadata: dict[str, Any] = {}
        for attr_name in ("name", "fs", "unit"):
            if hasattr(value, attr_name):
                metadata[attr_name] = getattr(value, attr_name)
        return normalize_signal(
            key=key, name=str(name), samples=samples, time=time, fs=fs, unit=unit, metadata=metadata,
        )
