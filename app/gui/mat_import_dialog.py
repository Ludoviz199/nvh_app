from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from app.core.models.signals import MeasurementFile
from app.workflows.mat_import import needs_original_fs, parse_original_fs, suggested_role


ROLE_OPTIONS = ["", "tacho", "acc", "mic", "other"]
UNIT_OPTIONS = ["", "m/s^2", "g", "Pa", "V", "rpm", "Nm", "km/h", "m", "deg"]


class MatImportDialog(QDialog):
    """Complete an imported MAT measurement before adding it to the project."""

    def __init__(self, measurement: MeasurementFile, parent=None):
        super().__init__(parent)
        self.setWindowTitle("MAT import configuration")
        self.resize(790, 480)
        layout = QVBoxLayout(self)
        self.keys = measurement.signal_keys()
        structure = measurement.metadata["mat_layout"]
        summary = QLabel(f"{structure} structure   ·   {len(self.keys)} channels   ·   {measurement.source_path.name}")
        summary.setTextFormat(Qt.PlainText)
        summary.setWordWrap(True)
        layout.addWidget(summary)

        form = QFormLayout()
        self.name_edit = QLineEdit(measurement.source_path.stem)
        form.addRow("Dataset name", self.name_edit)
        self.missing_counts = {
            sig.n_samples for sig in measurement.signals.values() if needs_original_fs(sig)
        }
        self.fs_edit = None
        if self.missing_counts:
            self.fs_edit = QLineEdit()
            self.fs_edit.setPlaceholderText("Acquisition rate for channels missing both time and fs")
            form.addRow("Original fs [Hz]", self.fs_edit)
            self.rate_info = QLabel()
            self.rate_info.setWordWrap(True)
            form.addRow("", self.rate_info)
        layout.addLayout(form)

        self.table = QTableWidget(len(self.keys), 5)
        self.table.setHorizontalHeaderLabels(["Channel", "Samples", "Original fs [Hz]", "Role", "Unit"])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        for row, key in enumerate(self.keys):
            sig = measurement.signals[key]
            name = key if key == sig.name else f"{key} | {sig.name}"
            rate = sig.fs if sig.fs is not None else sig.inferred_fs_from_time()
            rate_label = f"{rate:g}" if rate is not None else "From input above"
            for col, value in enumerate((name, f"{sig.n_samples:,}", rate_label)):
                self._set_text(row, col, value)

            role = QComboBox()
            role.addItems(ROLE_OPTIONS)
            role.setCurrentText(suggested_role(sig))
            self.table.setCellWidget(row, 3, role)
            if sig.unit:
                self._set_text(row, 4, sig.unit)
            else:
                unit = QComboBox()
                unit.setEditable(True)
                unit.addItems(UNIT_OPTIONS)
                unit.lineEdit().setPlaceholderText("Unknown")
                unit.setMinimumWidth(108)
                self.table.setCellWidget(row, 4, unit)
        layout.addWidget(self.table, 1)

        note = QLabel(
            "Review the suggested roles. Leave unknown units blank. Unit labels do not rescale samples. "
            "Microphone SPL requires values in Pa. Set Target fs and TTL pulses per revolution in Analysis."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.import_button = buttons.button(QDialogButtonBox.Ok)
        self.import_button.setText("Import")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        if self.fs_edit is not None:
            self.fs_edit.textChanged.connect(self._check_rate)
            self._check_rate()
            self.fs_edit.setFocus()

    def _set_text(self, row: int, column: int, value: str) -> None:
        item = QTableWidgetItem(value)
        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
        item.setToolTip(value)
        self.table.setItem(row, column, item)

    def _check_rate(self) -> None:
        try:
            fs = parse_original_fs(self.fs_edit.text())
        except ValueError as exc:
            self.rate_info.setText(str(exc))
            self.import_button.setEnabled(False)
            return
        if len(self.missing_counts) == 1:
            duration = next(iter(self.missing_counts)) / fs
            self.rate_info.setText(f"Recording duration at this rate   {duration:.8g} s")
        else:
            self.rate_info.setText("This rate applies to every channel without a time vector or fs.")
        self.import_button.setEnabled(True)

    def import_config(self) -> dict:
        config = {"units": {}}
        if self.fs_edit is not None:
            config["original_fs"] = parse_original_fs(self.fs_edit.text())
        for row, key in enumerate(self.keys):
            unit = self.table.cellWidget(row, 4)
            if unit is not None and unit.currentText().strip():
                config["units"][key] = unit.currentText().strip()
        return config

    def assignments(self) -> dict:
        return {
            key: {"role": self.table.cellWidget(row, 3).currentText(), "group": "", "axis": ""}
            for row, key in enumerate(self.keys)
        }
