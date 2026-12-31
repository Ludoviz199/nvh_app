from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.core.io.base import BaseLoader
from app.core.io.loaders_utils import dataframe_to_measurement
from app.core.io.vmgears import try_load_vmgears
from app.core.models.signals import MeasurementFile


class TxtLoader(BaseLoader):
    format_name = "txt"
    extensions = (".txt", ".dat")

    def load(self, path: Path) -> MeasurementFile:
        if path.suffix.lower() == ".txt":
            measurement = try_load_vmgears(path)
            if measurement is not None:
                return measurement
        df = pd.read_csv(path, sep=None, engine="python")
        return dataframe_to_measurement(df, path=path, format_name=self.format_name)
