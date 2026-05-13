from __future__ import annotations

import uuid
import numpy as np

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from app.workflows.analysis_prep import collect_mapped_channels, validate_analysis_inputs

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.gui.state import AppState
from app.workflows.import_workflow import build_registry, import_measurement
from app.workflows.project_io import save_project, load_project
from app.workflows.analysis_config_builder import (
    build_dataset_analysis_config,
    validate_manual_time_window,
)


ROLE_OPTIONS = ["", "tacho", "acc", "mic", "other"]
GROUP_OPTIONS = ["", "gearbox", "motor", "housing", "acoustic", "generic"]
AXIS_OPTIONS = ["", "x", "y", "z"]


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()

        self.state = AppState()
        self.registry = build_registry()

        self.setWindowTitle("NVH App")
        self.resize(1380, 860)

        self._build_ui()
        self._refresh_all()

    # =========================================================
    # UI
    # =========================================================

    def _build_ui(self) -> None:
        self.tabs = QTabWidget(self)
        self.setCentralWidget(self.tabs)

        self.import_tab = QWidget()
        self.mapping_tab = QWidget()
        self.analysis_tab = QWidget()
        self.results_tab = QWidget()

        self.tabs.addTab(self.import_tab, "Import")
        self.tabs.addTab(self.mapping_tab, "Mapping")
        self.tabs.addTab(self.analysis_tab, "Analysis")
        self.tabs.addTab(self.results_tab, "Results")

        self._build_import_tab()
        self._build_mapping_tab()
        self._build_analysis_tab()
        self._build_results_tab()

    # =========================================================
    # IMPORT TAB
    # =========================================================

    def _build_import_tab(self) -> None:
        layout = QVBoxLayout(self.import_tab)

        top_bar = QHBoxLayout()

        self.btn_add = QPushButton("Add file")
        self.btn_remove = QPushButton("Remove")
        self.btn_rename = QPushButton("Rename")
        self.btn_tags = QPushButton("Tags")
        self.btn_save = QPushButton("Save project")
        self.btn_open = QPushButton("Open project")

        self.btn_add.clicked.connect(self._add_dataset)
        self.btn_remove.clicked.connect(self._remove_dataset)
        self.btn_rename.clicked.connect(self._rename_dataset)
        self.btn_tags.clicked.connect(self._edit_tags)
        self.btn_save.clicked.connect(self._save_project)
        self.btn_open.clicked.connect(self._open_project)

        top_bar.addWidget(self.btn_add)
        top_bar.addWidget(self.btn_remove)
        top_bar.addWidget(self.btn_rename)
        top_bar.addWidget(self.btn_tags)
        top_bar.addWidget(self.btn_save)
        top_bar.addWidget(self.btn_open)
        top_bar.addStretch()

        splitter = QSplitter(Qt.Horizontal)

        # LEFT
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)

        self.dataset_list = QListWidget()
        self.dataset_list.currentItemChanged.connect(self._on_dataset_selected)

        self.signal_list = QListWidget()
        self.signal_list.currentItemChanged.connect(self._on_signal_selected)

        left_layout.addWidget(QLabel("Datasets"))
        left_layout.addWidget(self.dataset_list)
        left_layout.addWidget(QLabel("Signals"))
        left_layout.addWidget(self.signal_list)

        # RIGHT
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)

        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)

        self.details = QTextEdit()
        self.details.setReadOnly(True)

        right_layout.addWidget(QLabel("Signal preview"))
        right_layout.addWidget(self.canvas, stretch=4)
        right_layout.addWidget(QLabel("Signal details"))
        right_layout.addWidget(self.details, stretch=2)

        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setSizes([420, 960])

        layout.addLayout(top_bar)
        layout.addWidget(splitter)

    # =========================================================
    # MAPPING TAB
    # =========================================================

    def _build_mapping_tab(self) -> None:
        layout = QVBoxLayout(self.mapping_tab)

        top_bar = QHBoxLayout()
        self.mapping_dataset_combo = QComboBox()
        self.mapping_dataset_combo.currentIndexChanged.connect(self._on_mapping_dataset_changed)

        self.btn_apply_mapping = QPushButton("Apply mapping changes")
        self.btn_apply_mapping.clicked.connect(self._apply_mapping_table)

        self.mapping_status = QLabel("No dataset selected")

        top_bar.addWidget(QLabel("Dataset:"))
        top_bar.addWidget(self.mapping_dataset_combo)
        top_bar.addWidget(self.btn_apply_mapping)
        top_bar.addStretch()
        top_bar.addWidget(self.mapping_status)

        self.mapping_table = QTableWidget(0, 5)
        self.mapping_table.setHorizontalHeaderLabels(
            ["signal_key", "signal_name", "role", "group", "axis"]
        )
        self.mapping_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

        self.mapping_preview = QTextEdit()
        self.mapping_preview.setReadOnly(True)

        layout.addLayout(top_bar)
        layout.addWidget(self.mapping_table, stretch=4)
        layout.addWidget(QLabel("Current dataset mapping preview"))
        layout.addWidget(self.mapping_preview, stretch=2)

    # =========================================================
    # ANALYSIS TAB
    # =========================================================

    def _build_analysis_tab(self) -> None:
        layout = QVBoxLayout(self.analysis_tab)

        top_bar = QHBoxLayout()

        self.analysis_dataset_combo = QComboBox()
        self.analysis_dataset_combo.currentIndexChanged.connect(self._on_analysis_dataset_changed)

        self.btn_refresh_analysis = QPushButton("Refresh analysis view")
        self.btn_refresh_analysis.clicked.connect(self._refresh_analysis_tab)

        top_bar.addWidget(QLabel("Dataset:"))
        top_bar.addWidget(self.analysis_dataset_combo)
        top_bar.addWidget(self.btn_refresh_analysis)
        top_bar.addStretch()

        self.analysis_status = QLabel("No dataset selected")

        form_widget = QWidget()
        form_layout = QFormLayout(form_widget)

        self.analysis_t_start = QLineEdit()
        self.analysis_t_end = QLineEdit()
        self.analysis_target_fs = QLineEdit("25600")
        self.analysis_dt = QLineEdit("0.4")
        self.analysis_overlap = QLineEdit("0.5")

        form_layout.addRow("Start time [s]", self.analysis_t_start)
        form_layout.addRow("End time [s]", self.analysis_t_end)
        form_layout.addRow("Target fs [Hz]", self.analysis_target_fs)
        form_layout.addRow("STFT dt [s]", self.analysis_dt)
        form_layout.addRow("Overlap [0..1]", self.analysis_overlap)

        self.btn_store_analysis_config = QPushButton("Store analysis config")
        self.btn_store_analysis_config.clicked.connect(self._store_analysis_config)

        self.analysis_summary = QTextEdit()
        self.analysis_summary.setReadOnly(True)

        layout.addLayout(top_bar)
        layout.addWidget(self.analysis_status)
        layout.addWidget(QLabel("Analysis parameters"))
        layout.addWidget(form_widget)
        layout.addWidget(self.btn_store_analysis_config)
        layout.addWidget(QLabel("Mapped channels used for analysis"))
        layout.addWidget(self.analysis_summary)

    def _refresh_analysis_tab(self) -> None:
        ds = self._get_current_dataset()

        self.analysis_dataset_combo.blockSignals(True)
        self.analysis_dataset_combo.clear()

        current_idx = -1
        for idx, dataset in enumerate(self.state.datasets):
            self.analysis_dataset_combo.addItem(dataset["name"], dataset["id"])
            if dataset["id"] == self.state.current_dataset_id:
                current_idx = idx

        if current_idx >= 0:
            self.analysis_dataset_combo.setCurrentIndex(current_idx)

        self.analysis_dataset_combo.blockSignals(False)

        if not ds:
            self.analysis_status.setText("No dataset selected")
            self.analysis_summary.clear()
            return

        mapped = collect_mapped_channels(ds)
        validation_errors = validate_analysis_inputs(ds)

        self.analysis_status.setText(
            f"Dataset: {ds['name']} | "
            f"Tacho: {len(mapped['tacho'])} | "
            f"Acc: {len(mapped['acc'])} | "
            f"Mic: {len(mapped['mic'])}"
        )

        lines = []

        if validation_errors:
            lines.append("Validation:")
            for msg in validation_errors:
                lines.append(f"- {msg}")
            lines.append("")

        lines.append("Tacho:")
        if mapped["tacho"]:
            for ch in mapped["tacho"]:
                lines.append(
                    f"- {ch['signal_key']} | {ch['name']} | unit={ch['unit']} | fs={ch['fs']}"
                )
        else:
            lines.append("- none")

        lines.append("")
        lines.append("Accelerometers:")
        if mapped["acc"]:
            for ch in mapped["acc"]:
                lines.append(
                    f"- {ch['signal_key']} | {ch['name']} | "
                    f"group={ch['group'] or '-'} | axis={ch['axis'] or '-'} | "
                    f"unit={ch['unit']} | fs={ch['fs']}"
                )
        else:
            lines.append("- none")

        lines.append("")
        lines.append("Microphones:")
        if mapped["mic"]:
            for ch in mapped["mic"]:
                lines.append(
                    f"- {ch['signal_key']} | {ch['name']} | "
                    f"group={ch['group'] or '-'} | axis={ch['axis'] or '-'} | "
                    f"unit={ch['unit']} | fs={ch['fs']}"
                )
        else:
            lines.append("- none")

        lines.append("")
        lines.append("Other:")
        if mapped["other"]:
            for ch in mapped["other"]:
                lines.append(
                    f"- {ch['signal_key']} | {ch['name']} | role=other | "
                    f"group={ch['group'] or '-'} | axis={ch['axis'] or '-'}"
                )
        else:
            lines.append("- none")

        self.analysis_summary.setPlainText("\n".join(lines))


    def _on_analysis_dataset_changed(self, index: int) -> None:
        dataset_id = self.analysis_dataset_combo.currentData()
        if dataset_id is None:
            return

        self.state.current_dataset_id = dataset_id
        self._refresh_datasets()
        self._refresh_signals()
        self._refresh_mapping_tab()
        self._refresh_analysis_tab()
    
    # =========================================================
    # RESULTS TAB
    # =========================================================

    def _build_results_tab(self) -> None:
        layout = QVBoxLayout(self.results_tab)

        text = QTextEdit()
        text.setReadOnly(True)
        text.setPlainText(
            "Results will live here.\n\n"
            "Planned content:\n"
            "- processing log\n"
            "- generated plots\n"
            "- rerun analysis\n"
            "- export results"
        )

        layout.addWidget(text)

    # =========================================================
    # DATASET MANAGEMENT
    # =========================================================

    def _add_dataset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select file")
        if not path:
            return

        try:
            measurement = import_measurement(path)
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
            return

        default_name = (
            measurement.source_path.stem
            if hasattr(measurement, "source_path")
            else f"Dataset_{len(self.state.datasets) + 1}"
        )

        name, ok = QInputDialog.getText(
            self,
            "Dataset name",
            "Name:",
            text=default_name,
        )
        if not ok or not name:
            name = default_name

        dataset = {
            "id": str(uuid.uuid4()),
            "name": name,
            "raw": measurement,
            "tags": [],
            "assignments": {},
        }

        self.state.datasets.append(dataset)
        self.state.current_dataset_id = dataset["id"]

        self._refresh_all()

    def _remove_dataset(self) -> None:
        item = self.dataset_list.currentItem()
        if not item:
            return

        dataset_id = item.data(Qt.UserRole)

        self.state.datasets = [
            d for d in self.state.datasets if d["id"] != dataset_id
        ]

        if self.state.current_dataset_id == dataset_id:
            self.state.current_dataset_id = None

        if self.state.datasets and self.state.current_dataset_id is None:
            self.state.current_dataset_id = self.state.datasets[0]["id"]

        self._refresh_all()

    def _rename_dataset(self) -> None:
        ds = self._get_current_dataset()
        if not ds:
            return

        name, ok = QInputDialog.getText(
            self,
            "Rename dataset",
            "Name:",
            text=ds["name"],
        )
        if ok and name:
            ds["name"] = name
            self._refresh_all()

    def _edit_tags(self) -> None:
        ds = self._get_current_dataset()
        if not ds:
            return

        tags, ok = QInputDialog.getText(
            self,
            "Edit tags",
            "Comma separated:",
            text=",".join(ds["tags"]),
        )

        if ok:
            ds["tags"] = [t.strip() for t in tags.split(",") if t.strip()]
            self._refresh_all()

    # =========================================================
    # PROJECT IO
    # =========================================================

    def _save_project(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save project",
            "",
            "JSON files (*.json);;All files (*)",
        )
        if not path:
            return

        try:
            save_project(self.state, path)
            QMessageBox.information(self, "Project saved", f"Project saved to:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Save error", str(e))

    def _open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open project",
            "",
            "JSON files (*.json);;All files (*)",
        )
        if not path:
            return

        try:
            self.state = load_project(path)
            self._refresh_all()
            QMessageBox.information(self, "Project loaded", f"Project loaded from:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Open error", str(e))

    # =========================================================
    # REFRESH
    # =========================================================

    def _refresh_all(self) -> None:
        if self.state.current_dataset_id is None and self.state.datasets:
            self.state.current_dataset_id = self.state.datasets[0]["id"]

        self._refresh_datasets()
        self._refresh_signals()
        self._refresh_mapping_tab()
        self._refresh_analysis_tab()

    def _refresh_datasets(self) -> None:
        self.dataset_list.blockSignals(True)
        self.dataset_list.clear()

        current_row = None

        for idx, ds in enumerate(self.state.datasets):
            label = ds["name"]
            if ds.get("tags"):
                label += f"  [{', '.join(ds['tags'])}]"

            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, ds["id"])
            self.dataset_list.addItem(item)

            if ds["id"] == self.state.current_dataset_id:
                current_row = idx

        self.dataset_list.blockSignals(False)

        if current_row is not None:
            self.dataset_list.setCurrentRow(current_row)

    def _refresh_signals(self) -> None:
        self.signal_list.blockSignals(True)
        self.signal_list.clear()

        ds = self._get_current_dataset()
        if not ds:
            self.signal_list.blockSignals(False)
            self.figure.clear()
            self.canvas.draw()
            self.details.clear()
            return

        for key, sig in ds["raw"].signals.items():
            display_name = getattr(sig, "name", key)
            item = QListWidgetItem(f"{key} | {display_name}")
            item.setData(Qt.UserRole, key)
            self.signal_list.addItem(item)

        self.signal_list.blockSignals(False)

        if self.signal_list.count() > 0:
            self.signal_list.setCurrentRow(0)

    def _refresh_mapping_tab(self) -> None:
        ds = self._get_current_dataset()

        self.mapping_dataset_combo.blockSignals(True)
        self.mapping_dataset_combo.clear()
        current_idx = -1

        for idx, dataset in enumerate(self.state.datasets):
            self.mapping_dataset_combo.addItem(dataset["name"], dataset["id"])
            if dataset["id"] == self.state.current_dataset_id:
                current_idx = idx

        if current_idx >= 0:
            self.mapping_dataset_combo.setCurrentIndex(current_idx)

        self.mapping_dataset_combo.blockSignals(False)

        self._populate_mapping_table()
        self._refresh_mapping_preview()

    def _populate_mapping_table(self) -> None:
        ds = self._get_current_dataset()
        self.mapping_table.setRowCount(0)

        if not ds:
            self.mapping_status.setText("No dataset selected")
            return

        self.mapping_status.setText(
            f"Editing mapping for: {ds['name']} ({len(ds['raw'].signals)} signals)"
        )

        for row, (signal_key, sig) in enumerate(ds["raw"].signals.items()):
            self.mapping_table.insertRow(row)

            key_item = QTableWidgetItem(signal_key)
            key_item.setFlags(key_item.flags() & ~Qt.ItemIsEditable)

            name_item = QTableWidgetItem(getattr(sig, "name", signal_key))
            name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)

            assignment = ds["assignments"].get(
                signal_key,
                {"role": "", "group": "", "axis": ""},
            )

            self.mapping_table.setItem(row, 0, key_item)
            self.mapping_table.setItem(row, 1, name_item)

            role_combo = QComboBox()
            role_combo.addItems(ROLE_OPTIONS)
            role_combo.setCurrentText(assignment.get("role", ""))
            self.mapping_table.setCellWidget(row, 2, role_combo)

            group_combo = QComboBox()
            group_combo.addItems(GROUP_OPTIONS)
            group_combo.setCurrentText(assignment.get("group", ""))
            self.mapping_table.setCellWidget(row, 3, group_combo)

            axis_combo = QComboBox()
            axis_combo.addItems(AXIS_OPTIONS)
            axis_combo.setCurrentText(assignment.get("axis", ""))
            self.mapping_table.setCellWidget(row, 4, axis_combo)

    def _refresh_mapping_preview(self) -> None:
        ds = self._get_current_dataset()
        if not ds:
            self.mapping_preview.clear()
            return

        lines = [
            f"Dataset: {ds['name']}",
            "",
            "Assigned channels:",
        ]

        has_any = False
        for signal_key, assignment in ds["assignments"].items():
            role = assignment.get("role", "")
            group = assignment.get("group", "")
            axis = assignment.get("axis", "")

            if any([role, group, axis]):
                has_any = True
                lines.append(
                    f"- {signal_key}: role={role or '-'}, group={group or '-'}, axis={axis or '-'}"
                )

        if not has_any:
            lines.append("- none")

        self.mapping_preview.setPlainText("\n".join(lines))

    # =========================================================
    # EVENTS
    # =========================================================

    def _on_dataset_selected(self, current, _):
        if not current:
            return

        self.state.current_dataset_id = current.data(Qt.UserRole)
        self._refresh_signals()
        self._refresh_mapping_tab()

    def _on_signal_selected(self, current, _):
        if not current:
            return

        ds = self._get_current_dataset()
        if not ds:
            return

        key = current.data(Qt.UserRole)
        sig = ds["raw"].signals[key]

        self._plot(sig, key)
        self._show_info(sig, signal_key=key, dataset_name=ds["name"])

    def _on_mapping_dataset_changed(self, index: int) -> None:
        dataset_id = self.mapping_dataset_combo.currentData()
        if dataset_id is None:
            return

        self.state.current_dataset_id = dataset_id
        self._refresh_datasets()
        self._refresh_signals()
        self._populate_mapping_table()
        self._refresh_mapping_preview()

    def _apply_mapping_table(self) -> None:
        ds = self._get_current_dataset()
        if not ds:
            return

        for row in range(self.mapping_table.rowCount()):
            signal_key = self.mapping_table.item(row, 0).text()

            role_combo = self.mapping_table.cellWidget(row, 2)
            group_combo = self.mapping_table.cellWidget(row, 3)
            axis_combo = self.mapping_table.cellWidget(row, 4)

            ds["assignments"][signal_key] = {
                "role": role_combo.currentText().strip(),
                "group": group_combo.currentText().strip(),
                "axis": axis_combo.currentText().strip(),
            }

        self._refresh_mapping_preview()
        self._refresh_analysis_tab()
        QMessageBox.information(
            self,
            "Mapping saved",
            f"Mapping updated for dataset '{ds['name']}'.",
        )

    # =========================================================
    # PLOT + DETAILS
    # =========================================================

    def _plot(self, sig, signal_key=None):
        y = sig.samples
        has_time = getattr(sig, "time", None) is not None
        x = sig.time if has_time else np.arange(len(y))

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.plot(x, y, linewidth=0.8)
        ax.set_title(getattr(sig, "name", signal_key if signal_key else "Signal"))
        ax.set_xlabel("Time [s]" if has_time else "Samples")
        ax.set_ylabel(getattr(sig, "unit", "Amplitude") or "Amplitude")
        ax.grid(True)
        self.canvas.draw()

    def _show_info(self, sig, signal_key=None, dataset_name=None):
        inferred_fs = None
        if hasattr(sig, "inferred_fs_from_time"):
            try:
                inferred_fs = sig.inferred_fs_from_time()
            except Exception:
                inferred_fs = None

        lines = []

        if dataset_name is not None:
            lines.append(f"Dataset: {dataset_name}")
        if signal_key is not None:
            lines.append(f"Signal key: {signal_key}")

        lines.append(f"Name: {getattr(sig, 'name', '')}")
        lines.append(f"Samples: {len(sig.samples)}")
        lines.append(f"Unit: {getattr(sig, 'unit', '')}")
        lines.append(f"fs (declared): {getattr(sig, 'fs', None)}")
        lines.append(f"fs (inferred): {inferred_fs}")
        lines.append(f"Has time vector: {getattr(sig, 'time', None) is not None}")

        if len(sig.samples) > 0:
            lines.extend([
                "",
                "Sample stats:",
                f"min = {np.min(sig.samples):.6g}",
                f"max = {np.max(sig.samples):.6g}",
                f"mean = {np.mean(sig.samples):.6g}",
            ])

        self.details.setPlainText("\n".join(lines))

    # =========================================================
    # HELPERS
    # =========================================================

    def _get_current_dataset(self):
        for ds in self.state.datasets:
            if ds["id"] == self.state.current_dataset_id:
                return ds
        return None
    
    