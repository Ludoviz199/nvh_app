from __future__ import annotations

from pathlib import Path

from app.core.io.base import BaseLoader


class LoaderRegistry:
    def __init__(self) -> None:
        self._loaders: list[type[BaseLoader]] = []

    def register(self, loader_cls: type[BaseLoader]) -> None:
        if loader_cls not in self._loaders:
            self._loaders.append(loader_cls)

    def get_loader_for_path(self, path: Path) -> BaseLoader:
        for loader_cls in self._loaders:
            if loader_cls.supports(path):
                return loader_cls()
        raise ValueError(f"No loader registered for extension: {path.suffix}")

    def list_supported_extensions(self) -> list[str]:
        exts: list[str] = []
        for loader_cls in self._loaders:
            exts.extend(loader_cls.extensions)
        return sorted(set(exts))
