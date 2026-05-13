This ZIP updates the project to a generic multi-dataset architecture.

Main changes:
- No more hardcoded FW/BW datasets.
- You can load any number of files.
- Each dataset has a free display name.
- Optional dataset tags can be edited.
- Mapping is dynamic per signal:
  - role
  - group
  - axis
- Import/Mapping are now separated from future Analysis/Results.

Suggested overwrite targets in your project:
- app/main.py
- app/gui/main_window.py
- app/gui/state.py
- app/core/models/signals.py
- app/core/io/base.py
- app/core/io/registry.py
- app/core/io/loaders_utils.py
- app/core/io/mat_loader.py
- app/core/io/csv_loader.py
- app/core/io/txt_loader.py
- app/workflows/import_workflow.py
- .vscode/launch.json

Required packages:
pip install PySide6 matplotlib numpy scipy pandas
