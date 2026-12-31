from __future__ import annotations

import json
from pathlib import Path

from app.gui.state import AppState
from app.workflows.import_workflow import import_measurement
from app.workflows.mat_import import apply_mat_config


PROJECT_FILE_VERSION = 1


def save_project(state: AppState, path: str | Path) -> None:
    project_path = Path(path)

    payload = {
        "version": PROJECT_FILE_VERSION,
        "current_dataset_id": state.current_dataset_id,
        "analysis_config": state.analysis_config,
        "results_config": state.results_config,
        "datasets": [],
    }

    for ds in state.datasets:
        raw = ds["raw"]

        payload["datasets"].append(
            {
                "id": ds["id"],
                "name": ds["name"],
                "source_path": str(raw.source_path),
                "format_name": raw.format_name,
                "tags": ds.get("tags", []),
                "assignments": ds.get("assignments", {}),
                "import_config": ds.get("import_config", {}),
            }
        )

    project_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_project(path: str | Path) -> AppState:
    project_path = Path(path)
    payload = json.loads(project_path.read_text(encoding="utf-8"))

    state = AppState()
    state.current_dataset_id = payload.get("current_dataset_id")
    state.analysis_config = payload.get("analysis_config", {})
    state.results_config = payload.get("results_config", {})

    for ds_payload in payload.get("datasets", []):
        source_path = Path(ds_payload["source_path"])
        measurement = import_measurement(source_path)
        import_config = ds_payload.get("import_config", {})
        if measurement.format_name == "mat" and import_config:
            apply_mat_config(measurement, import_config)

        dataset = {
            "id": ds_payload["id"],
            "name": ds_payload["name"],
            "raw": measurement,
            "tags": ds_payload.get("tags", []),
            "assignments": ds_payload.get("assignments", {}),
            "import_config": import_config,
        }

        state.datasets.append(dataset)

    if state.current_dataset_id is None and state.datasets:
        state.current_dataset_id = state.datasets[0]["id"]

    return state
