from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from app.core.models.signals import MeasurementFile


class BaseLoader(ABC):
    format_name: str = "unknown"
    extensions: tuple[str, ...] = ()

    @classmethod
    def supports(cls, path: Path) -> bool:
        return path.suffix.lower() in cls.extensions

    @abstractmethod
    def load(self, path: Path) -> MeasurementFile:
        raise NotImplementedError
