from __future__ import annotations

from dataclasses import dataclass, field
import uuid

from app.core.models.signals import LoadedDataset, MeasurementFile


@dataclass(slots=True)
class AppState:
    datasets: list[LoadedDataset] = field(default_factory=list)
    current_dataset_id: str | None = None
    analysis_config: dict = field(default_factory=dict)
    last_results: dict = field(default_factory=dict)

    def add_dataset(self, measurement: MeasurementFile, display_name: str | None = None) -> LoadedDataset:
        dataset_id = uuid.uuid4().hex[:8]
        if not display_name:
            display_name = measurement.source_path.stem
        ds = LoadedDataset(dataset_id=dataset_id, display_name=display_name, raw=measurement)
        self.datasets.append(ds)
        self.current_dataset_id = dataset_id
        return ds

    def get_dataset(self, dataset_id: str) -> LoadedDataset | None:
        for ds in self.datasets:
            if ds.dataset_id == dataset_id:
                return ds
        return None

    def current_dataset(self) -> LoadedDataset | None:
        if self.current_dataset_id is None:
            return None
        return self.get_dataset(self.current_dataset_id)

    def remove_dataset(self, dataset_id: str) -> None:
        self.datasets = [ds for ds in self.datasets if ds.dataset_id != dataset_id]
        if self.current_dataset_id == dataset_id:
            self.current_dataset_id = self.datasets[0].dataset_id if self.datasets else None
