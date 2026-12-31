from __future__ import annotations

from pathlib import Path

from app.core.io.csv_loader import CsvLoader
from app.core.io.mat_loader import MatLoader
from app.core.io.registry import LoaderRegistry
from app.core.io.txt_loader import TxtLoader
from app.core.models.signals import MeasurementFile


def build_registry() -> LoaderRegistry:
    registry = LoaderRegistry()
    registry.register(MatLoader)
    registry.register(CsvLoader)
    registry.register(TxtLoader)
    return registry


def import_measurement(path: str | Path) -> MeasurementFile:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    registry = build_registry()
    loader = registry.get_loader_for_path(file_path)
    return loader.load(file_path)


def initial_assignments(measurement: MeasurementFile) -> dict:
    """Use roles supplied by a file reader only when adding a new dataset."""
    return {
        key: {"role": sig.metadata["role"], "group": "", "axis": ""}
        for key, sig in measurement.signals.items()
        if sig.metadata.get("role")
    }
