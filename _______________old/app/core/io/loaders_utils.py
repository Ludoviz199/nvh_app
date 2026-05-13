from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.core.models.signals import MeasurementFile, SignalData

_TIME_CANDIDATES = {"time", "t", "tempo", "seconds", "sec", "timestamp"}


def normalize_signal(*, key: str, name: str | None, samples: Any, time: Any | None = None, fs: float | None = None, unit: str | None = None, metadata: dict[str, Any] | None = None) -> SignalData:
    return SignalData(
        name=name or key,
        samples=np.asarray(samples).squeeze(),
        time=None if time is None else np.asarray(time).squeeze(),
        fs=None if fs is None else float(fs),
        unit=unit,
        metadata=metadata or {},
    )


def detect_time_column(columns: list[str]) -> str | None:
    for col in columns:
        clean = re.sub(r"\s+", "", col.strip().lower())
        if clean in _TIME_CANDIDATES:
            return col
    return None


def dataframe_to_measurement(df: pd.DataFrame, *, path: Path, format_name: str, metadata: dict[str, Any] | None = None) -> MeasurementFile:
    columns = [str(c) for c in df.columns]
    time_col = detect_time_column(columns)
    time = df[time_col].to_numpy() if time_col is not None else None
    signals: dict[str, SignalData] = {}
    for col in columns:
        if col == time_col:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        if series.isna().all():
            continue
        signals[col] = normalize_signal(key=col, name=col, samples=series.to_numpy(), time=time)
    return MeasurementFile(source_path=path, format_name=format_name, signals=signals, metadata=metadata or {"columns": columns, "time_column": time_col})
