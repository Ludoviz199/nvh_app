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
            else:
                if isinstance(value, (str, int, float, np.ndarray)):
                    extra_metadata[key] = value
        if not signals:
            raise ValueError(f"No Signal_* structures found in MAT file: {path.name}.")
        return MeasurementFile(source_path=path, format_name=self.format_name, signals=signals, metadata=extra_metadata)

    def _parse_signal_object(self, key: str, value: Any) -> SignalData | None:
        samples = getattr(value, "signal", None)
        if samples is None:
            return None
        name = getattr(value, "name", key)
        time = getattr(value, "time", None)
        fs = getattr(value, "fs", None)
        unit = getattr(value, "unit", None)
        metadata: dict[str, Any] = {}
        for attr_name in ("name", "fs", "unit"):
            if hasattr(value, attr_name):
                metadata[attr_name] = getattr(value, attr_name)
        return normalize_signal(key=key, name=str(name), samples=np.asarray(samples), time=None if time is None else np.asarray(time), fs=None if fs is None else float(fs), unit=None if unit is None else str(unit), metadata=metadata)
