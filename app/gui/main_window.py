from __future__ import annotations

import uuid
import numpy as np

import csv
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QLineEdit,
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
    QStatusBar,
)

from app.workflows.stft_runner import (
    get_available_stft_channels,
    run_stft_for_channel,
    run_stft_for_all_channels,
)

from app.gui.state import AppState
from app.workflows.import_workflow import build_registry, import_measurement
from app.workflows.project_io import save_project, load_project
from app.workflows.analysis_prep import collect_mapped_channels, validate_analysis_inputs
from app.workflows.analysis_config_builder import (
    build_dataset_analysis_config,
    validate_manual_time_window,
    validate_speed_source_config,
)

from app.workflows.order_cut_runner import (
    parse_orders,
    run_order_cuts_for_channel,
    run_order_cuts_for_all_channels,
)

from app.workflows.compare_order_cut import run_compare_order_cut
from app.workflows.compare_stft import run_compare_stft

from app.workflows.rms_band_runner import (
    parse_rms_bands,
    run_rms_bands_for_channel,
    run_rms_bands_for_all_channels,
)
from app.workflows.compare_rms_band import run_compare_rms_bands

from PySide6.QtWidgets import QAbstractItemView

ROLE_OPTIONS = ["", "tacho", "acc", "mic", "other"]
GROUP_OPTIONS = ["", "gearbox", "motor", "housing", "acoustic", "generic"]
AXIS_OPTIONS = ["", "x", "y", "z"]
SPEED_MODE_OPTIONS = [
    ("RPM direct", "rpm_direct"),
    ("TTL pulse", "ttl_pulse"),
]
TTL_EDGE_OPTIONS = ["rising", "falling"]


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

        self.analysis_speed_signal = QComboBox()
        self.analysis_speed_mode = QComboBox()
        for label, value in SPEED_MODE_OPTIONS:
            self.analysis_speed_mode.addItem(label, value)
        self.analysis_speed_mode.currentIndexChanged.connect(self._on_speed_mode_changed)

        self.analysis_speed_fs_override = QLineEdit()
        self.analysis_pulses_per_rev = QLineEdit()
        self.analysis_ttl_threshold = QLineEdit("2.5")
        self.analysis_ttl_edge = QComboBox()
        self.analysis_ttl_edge.addItems(TTL_EDGE_OPTIONS)
        self.analysis_ttl_min_pulse_distance = QLineEdit()
        self.analysis_ttl_smooth_window = QLineEdit("1")

        form_layout.addRow("Start time [s]", self.analysis_t_start)
        form_layout.addRow("End time [s]", self.analysis_t_end)
        form_layout.addRow("Target fs [Hz]", self.analysis_target_fs)
        form_layout.addRow("STFT dt [s]", self.analysis_dt)
        form_layout.addRow("Overlap [0..1]", self.analysis_overlap)
        form_layout.addRow(QLabel("------ Speed source ------"), QLabel(""))
        form_layout.addRow("Speed signal", self.analysis_speed_signal)
        form_layout.addRow("Speed mode", self.analysis_speed_mode)
        form_layout.addRow("Speed fs override [Hz]", self.analysis_speed_fs_override)
        form_layout.addRow("TTL pulses / rev", self.analysis_pulses_per_rev)
        form_layout.addRow("TTL threshold", self.analysis_ttl_threshold)
        form_layout.addRow("TTL edge", self.analysis_ttl_edge)
        form_layout.addRow("TTL min pulse distance [s]", self.analysis_ttl_min_pulse_distance)
        form_layout.addRow("TTL smooth window", self.analysis_ttl_smooth_window)

        self.btn_store_analysis_config = QPushButton("Store analysis config")
        self.btn_preview_rpm = QPushButton("Preview RPM")
        self.btn_preview_rpm.clicked.connect(self._preview_rpm)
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
        layout.addWidget(self.btn_store_analysis_config)
        layout.addWidget(self.btn_preview_rpm)

        self._update_speed_mode_fields()

    # =========================================================
    # RESULTS TAB
    # =========================================================

    def _build_results_tab(self) -> None:
        layout = QVBoxLayout(self.results_tab)

        # =====================================================
        # COMMON SELECTION BAR
        # =====================================================
        top_bar = QHBoxLayout()

        self.results_dataset_combo = QComboBox()
        self.results_dataset_combo.setMinimumWidth(360)

        self.results_channel_type_combo = QComboBox()
        self.results_channel_type_combo.addItems(["acc", "mic", "other"])
        self.results_channel_type_combo.currentIndexChanged.connect(
            self._refresh_results_channel_combo
        )

        self.results_channel_combo = QComboBox()
        self.results_channel_combo.setMinimumWidth(360)

        self.results_y_axis_combo = QComboBox()
        self.results_y_axis_combo.addItem("RPM", "rpm")
        self.results_y_axis_combo.addItem("Time", "time")
        self.results_y_axis_combo.addItem("Frequency", "frequency")

        top_bar.addWidget(QLabel("Dataset:"))
        top_bar.addWidget(self.results_dataset_combo)
        top_bar.addWidget(QLabel("Channel type:"))
        top_bar.addWidget(self.results_channel_type_combo)
        top_bar.addWidget(QLabel("Channel:"))
        top_bar.addWidget(self.results_channel_combo)
        top_bar.addWidget(QLabel("Axis:"))
        top_bar.addWidget(self.results_y_axis_combo)
        top_bar.addStretch()

        # =====================================================
        # PROCESSING SUB-TABS
        # =====================================================
        self.results_processing_tabs = QTabWidget()
        self.results_processing_tabs.currentChanged.connect(
            self._on_results_processing_tab_changed
        )

        self.results_stft_tab = QWidget()
        self.results_order_tab = QWidget()
        self.results_rms_tab = QWidget()
        self.results_compare_tab = QWidget()
        self.results_matrix_tab = QWidget()
        self.results_export_tab = QWidget()

        self.results_processing_tabs.addTab(self.results_stft_tab, "STFT")
        self.results_processing_tabs.addTab(self.results_order_tab, "Order Cut")
        self.results_processing_tabs.addTab(self.results_rms_tab, "RMS Band")
        self.results_processing_tabs.addTab(self.results_compare_tab, "Compare")
        self.results_processing_tabs.addTab(self.results_matrix_tab, "Matrix")
        self.results_processing_tabs.addTab(self.results_export_tab, "Export")

        # =====================================================
        # STFT TAB
        # =====================================================
        stft_layout = QVBoxLayout(self.results_stft_tab)

        stft_action_bar = QHBoxLayout()

        self.btn_run_stft = QPushButton("Run STFT")
        self.btn_run_stft.clicked.connect(self._run_stft_preview)

        self.btn_compare_stft = QPushButton("Compare STFT")
        self.btn_compare_stft.clicked.connect(self._run_compare_stft)

        stft_action_bar.addWidget(self.btn_run_stft)
        stft_action_bar.addWidget(self.btn_compare_stft)
        stft_action_bar.addStretch()

        stft_param_bar = QHBoxLayout()

        self.results_stft_overlay_orders = QLineEdit("1, 2, 3")

        self.results_color_mode_combo = QComboBox()
        self.results_color_mode_combo.addItem("Full range", "full")
        self.results_color_mode_combo.addItem("Percentile 99", "p99")
        self.results_color_mode_combo.addItem("Manual", "manual")

        stft_param_bar.addWidget(QLabel("Overlay orders:"))
        stft_param_bar.addWidget(self.results_stft_overlay_orders)
        stft_param_bar.addWidget(QLabel("Color mode:"))
        stft_param_bar.addWidget(self.results_color_mode_combo)
        stft_param_bar.addStretch()

        stft_limits_bar = QHBoxLayout()

        self.results_rpm_min = QLineEdit()
        self.results_rpm_max = QLineEdit()
        self.results_freq_min = QLineEdit()
        self.results_freq_max = QLineEdit()
        self.results_amp_min = QLineEdit()
        self.results_amp_max = QLineEdit()

        stft_limits_bar.addWidget(QLabel("Y min"))
        stft_limits_bar.addWidget(self.results_rpm_min)
        stft_limits_bar.addWidget(QLabel("Y max"))
        stft_limits_bar.addWidget(self.results_rpm_max)
        stft_limits_bar.addWidget(QLabel("Freq min [Hz]"))
        stft_limits_bar.addWidget(self.results_freq_min)
        stft_limits_bar.addWidget(QLabel("Freq max [Hz]"))
        stft_limits_bar.addWidget(self.results_freq_max)
        stft_limits_bar.addWidget(QLabel("Amp min"))
        stft_limits_bar.addWidget(self.results_amp_min)
        stft_limits_bar.addWidget(QLabel("Amp max"))
        stft_limits_bar.addWidget(self.results_amp_max)

        stft_layout.addLayout(stft_action_bar)
        stft_layout.addLayout(stft_param_bar)
        stft_layout.addLayout(stft_limits_bar)
        stft_layout.addStretch()

        # =====================================================
        # ORDER CUT TAB
        # =====================================================
        order_layout = QVBoxLayout(self.results_order_tab)

        order_action_bar = QHBoxLayout()

        self.btn_run_order_cut = QPushButton("Run Order Cut")
        self.btn_run_order_cut.clicked.connect(self._run_order_cut_preview)

        self.btn_compare_order_cut = QPushButton("Compare Order Cut")
        self.btn_compare_order_cut.clicked.connect(self._run_compare_order_cut)

        order_action_bar.addWidget(self.btn_run_order_cut)
        order_action_bar.addWidget(self.btn_compare_order_cut)
        order_action_bar.addStretch()

        order_param_bar = QHBoxLayout()

        self.results_orders = QLineEdit("1, 2, 3")
        self.results_order_bandwidth = QLineEdit("0.25")

        order_param_bar.addWidget(QLabel("Orders:"))
        order_param_bar.addWidget(self.results_orders)
        order_param_bar.addWidget(QLabel("Bandwidth:"))
        order_param_bar.addWidget(self.results_order_bandwidth)
        order_param_bar.addStretch()

        order_limits_bar = QHBoxLayout()

        self.results_order_x_min = QLineEdit()
        self.results_order_x_max = QLineEdit()
        self.results_order_y_min = QLineEdit()
        self.results_order_y_max = QLineEdit()

        order_limits_bar.addWidget(QLabel("X min"))
        order_limits_bar.addWidget(self.results_order_x_min)
        order_limits_bar.addWidget(QLabel("X max"))
        order_limits_bar.addWidget(self.results_order_x_max)
        order_limits_bar.addWidget(QLabel("Y min"))
        order_limits_bar.addWidget(self.results_order_y_min)
        order_limits_bar.addWidget(QLabel("Y max"))
        order_limits_bar.addWidget(self.results_order_y_max)
        order_limits_bar.addStretch()

        order_layout.addLayout(order_action_bar)
        order_layout.addLayout(order_param_bar)
        order_layout.addLayout(order_limits_bar)
        order_layout.addStretch()

        # =====================================================
        # RMS BAND TAB
        # =====================================================
        rms_layout = QVBoxLayout(self.results_rms_tab)

        rms_action_bar = QHBoxLayout()

        self.btn_run_rms_band = QPushButton("Run RMS Band")
        self.btn_run_rms_band.clicked.connect(self._run_rms_band_preview)

        self.btn_compare_rms_band = QPushButton("Compare RMS Band")
        self.btn_compare_rms_band.clicked.connect(self._run_compare_rms_band)

        rms_action_bar.addWidget(self.btn_run_rms_band)
        rms_action_bar.addWidget(self.btn_compare_rms_band)
        rms_action_bar.addStretch()

        rms_param_bar = QHBoxLayout()

        self.results_rms_bands = QLineEdit("0-1000, 0-2500, 0-6400")

        rms_param_bar.addWidget(QLabel("RMS bands [Hz]:"))
        rms_param_bar.addWidget(self.results_rms_bands)
        rms_param_bar.addStretch()

        rms_layout.addLayout(rms_action_bar)
        rms_layout.addLayout(rms_param_bar)
        rms_layout.addStretch()

        # =====================================================
        # COMPARE TAB
        # =====================================================
        compare_layout = QVBoxLayout(self.results_compare_tab)

        compare_top_bar = QHBoxLayout()

        self.compare_analysis_type_combo = QComboBox()
        self.compare_analysis_type_combo.addItems(["STFT", "Order Cut", "RMS Band"])

        self.compare_reference_dataset_combo = QComboBox()

        self.compare_match_mode_combo = QComboBox()
        self.compare_match_mode_combo.addItem("Auto group + axis", "auto")
        self.compare_match_mode_combo.addItem("Manual", "manual")

        self.btn_prepare_manual_match = QPushButton("Prepare manual match")
        self.btn_prepare_manual_match.clicked.connect(self._populate_compare_manual_table)

        self.btn_run_advanced_compare = QPushButton("Run Advanced Compare")
        self.btn_run_advanced_compare.clicked.connect(self._run_advanced_compare)

        compare_top_bar.addWidget(QLabel("Analysis:"))
        compare_top_bar.addWidget(self.compare_analysis_type_combo)
        compare_top_bar.addWidget(QLabel("Reference dataset:"))
        compare_top_bar.addWidget(self.compare_reference_dataset_combo)
        compare_top_bar.addWidget(QLabel("Match mode:"))
        compare_top_bar.addWidget(self.compare_match_mode_combo)
        compare_top_bar.addWidget(self.btn_prepare_manual_match)
        compare_top_bar.addWidget(self.btn_run_advanced_compare)
        compare_top_bar.addStretch()

        self.compare_dataset_list = QListWidget()
        self.compare_dataset_list.setSelectionMode(QAbstractItemView.MultiSelection)

        compare_params_bar = QHBoxLayout()

        self.compare_stft_overlay_orders = QLineEdit("1, 2, 3")
        self.compare_orders = QLineEdit("1, 2, 3")
        self.compare_order_bandwidth = QLineEdit("0.25")
        self.compare_rms_bands = QLineEdit("0-1000, 0-2500, 0-6400")

        compare_params_bar.addWidget(QLabel("STFT overlay orders:"))
        compare_params_bar.addWidget(self.compare_stft_overlay_orders)
        compare_params_bar.addWidget(QLabel("OC orders:"))
        compare_params_bar.addWidget(self.compare_orders)
        compare_params_bar.addWidget(QLabel("OC bandwidth:"))
        compare_params_bar.addWidget(self.compare_order_bandwidth)
        compare_params_bar.addWidget(QLabel("RMS bands:"))
        compare_params_bar.addWidget(self.compare_rms_bands)
        compare_params_bar.addStretch()

        self.compare_manual_table = QTableWidget(0, 3)
        self.compare_manual_table.setHorizontalHeaderLabels(
            ["Dataset", "Channel", "Dataset ID"]
        )
        self.compare_manual_table.setColumnHidden(2, True)
        self.compare_manual_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

        compare_layout.addLayout(compare_top_bar)
        compare_layout.addWidget(QLabel("Datasets to compare against reference:"))
        compare_layout.addWidget(self.compare_dataset_list)
        compare_layout.addLayout(compare_params_bar)
        compare_layout.addWidget(QLabel("Manual channel matching:"))
        compare_layout.addWidget(self.compare_manual_table)

        # =====================================================
        # MATRIX TAB
        # =====================================================
        matrix_layout = QVBoxLayout(self.results_matrix_tab)

        matrix_top_bar = QHBoxLayout()

        self.matrix_analysis_type_combo = QComboBox()
        self.matrix_analysis_type_combo.addItems(["STFT"])

        self.btn_prepare_matrix_compare = QPushButton("Prepare STFT matrix")
        self.btn_prepare_matrix_compare.clicked.connect(self._populate_compare_matrix_table)

        self.btn_run_matrix_compare_stft = QPushButton("Run STFT matrix")
        self.btn_run_matrix_compare_stft.clicked.connect(self._run_matrix_compare_stft)

        matrix_top_bar.addWidget(QLabel("Analysis:"))
        matrix_top_bar.addWidget(self.matrix_analysis_type_combo)
        matrix_top_bar.addWidget(self.btn_prepare_matrix_compare)
        matrix_top_bar.addWidget(self.btn_run_matrix_compare_stft)
        matrix_top_bar.addStretch()

        matrix_help_label = QLabel(
            "Matrix compare uses the datasets selected in the Compare tab.\n"
            "Rows = datasets, columns = selected channels."
        )

        self.compare_matrix_table = QTableWidget(0, 3)
        self.compare_matrix_table.setHorizontalHeaderLabels(
            ["Dataset", "Channels", "Dataset ID"]
        )
        self.compare_matrix_table.setColumnHidden(2, True)
        self.compare_matrix_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

        matrix_layout.addLayout(matrix_top_bar)
        matrix_layout.addWidget(matrix_help_label)

        matrix_limits_bar = QHBoxLayout()

        self.matrix_rpm_min = QLineEdit()
        self.matrix_rpm_max = QLineEdit()

        self.matrix_freq_min = QLineEdit()
        self.matrix_freq_max = QLineEdit()

        self.matrix_amp_min = QLineEdit()
        self.matrix_amp_max = QLineEdit()

        self.matrix_color_mode = QComboBox()
        self.matrix_color_mode.addItem("Full range", "full")
        self.matrix_color_mode.addItem("Percentile 99", "p99")
        self.matrix_color_mode.addItem("Manual", "manual")

        matrix_limits_bar.addWidget(QLabel("Y min"))
        matrix_limits_bar.addWidget(self.matrix_rpm_min)

        matrix_limits_bar.addWidget(QLabel("Y max"))
        matrix_limits_bar.addWidget(self.matrix_rpm_max)

        matrix_limits_bar.addWidget(QLabel("Freq min"))
        matrix_limits_bar.addWidget(self.matrix_freq_min)

        matrix_limits_bar.addWidget(QLabel("Freq max"))
        matrix_limits_bar.addWidget(self.matrix_freq_max)

        matrix_limits_bar.addWidget(QLabel("Amp min"))
        matrix_limits_bar.addWidget(self.matrix_amp_min)

        matrix_limits_bar.addWidget(QLabel("Amp max"))
        matrix_limits_bar.addWidget(self.matrix_amp_max)

        matrix_limits_bar.addWidget(QLabel("Color"))
        matrix_limits_bar.addWidget(self.matrix_color_mode)

        matrix_layout.addLayout(matrix_limits_bar)

        matrix_layout.addWidget(self.compare_matrix_table)

        # =====================================================
        # EXPORT TAB
        # =====================================================
        export_layout = QVBoxLayout(self.results_export_tab)

        export_action_bar = QHBoxLayout()

        self.btn_export_last_results = QPushButton("Export last results")
        self.btn_export_last_results.clicked.connect(self._export_last_results)

        self.btn_save_current_figure = QPushButton("Save figure")
        self.btn_save_current_figure.clicked.connect(self._save_current_figure)

        self.results_fig_preset_combo = QComboBox()
        self.results_fig_preset_combo.addItem("Presentation 16:9", (16.0, 9.0))
        self.results_fig_preset_combo.addItem("Large compare 18x10", (18.0, 10.0))
        self.results_fig_preset_combo.addItem("Technical doc 12x8", (12.0, 8.0))
        self.results_fig_preset_combo.addItem("Single plot 8x6", (8.0, 6.0))
        self.results_fig_preset_combo.addItem("A4 landscape", (11.7, 8.3))
        self.results_fig_preset_combo.addItem("A4 portrait", (8.3, 11.7))
        self.results_fig_preset_combo.addItem("Custom", None)
        self.results_fig_preset_combo.currentIndexChanged.connect(
            self._on_figure_preset_changed
        )

        self.results_fig_width = QLineEdit("12")
        self.results_fig_height = QLineEdit("8")

        export_action_bar.addWidget(self.btn_export_last_results)
        export_action_bar.addWidget(self.btn_save_current_figure)
        export_action_bar.addWidget(QLabel("Figure preset:"))
        export_action_bar.addWidget(self.results_fig_preset_combo)
        export_action_bar.addWidget(QLabel("Fig width [in]:"))
        export_action_bar.addWidget(self.results_fig_width)
        export_action_bar.addWidget(QLabel("Fig height [in]:"))
        export_action_bar.addWidget(self.results_fig_height)
        export_action_bar.addStretch()

        export_layout.addLayout(export_action_bar)
        export_layout.addWidget(
            QLabel(
                "Export last results saves the last computed STFT / Order Cut / RMS data.\n"
                "Save figure exports the current plot as PNG/JPG/PDF/SVG.\n\n"
                "Suggested figure sizes:\n"
                "16 x 9 in  - widescreen report\n"
                "12 x 8 in  - technical document\n"
                "18 x 10 in - large STFT compare / 2x2 plots\n"
                "8 x 6 in   - single plot"
            )
        )

        self._on_figure_preset_changed(self.results_fig_preset_combo.currentIndex())

        export_layout.addStretch()

        # =====================================================
        # OUTPUT AREA
        # =====================================================
        self.results_status = None
        self.statusBar().showMessage("Ready")

        self.results_figure = Figure()
        self.results_canvas = FigureCanvas(self.results_figure)

        self.results_info = QTextEdit()
        self.results_info.setReadOnly(True)

        # =====================================================
        # FINAL LAYOUT: compact params / plot-info splitter
        # =====================================================
        plot_info_splitter = QSplitter(Qt.Vertical)
        plot_info_splitter.setChildrenCollapsible(False)

        plot_container = QWidget()
        plot_layout = QVBoxLayout(plot_container)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.setSpacing(0)
        plot_layout.addWidget(self.results_canvas)

        info_container = QWidget()
        info_layout = QVBoxLayout(info_container)
        info_layout.setContentsMargins(0, 0, 0, 0)
        info_layout.setSpacing(2)
        info_layout.addWidget(QLabel("Results info"))
        info_layout.addWidget(self.results_info)

        plot_info_splitter.addWidget(plot_container)
        plot_info_splitter.addWidget(info_container)

        plot_info_splitter.setStretchFactor(0, 8)
        plot_info_splitter.setStretchFactor(1, 2)
        plot_info_splitter.setSizes([800, 180])

        layout.addLayout(top_bar)
        layout.addWidget(self.results_processing_tabs)
        layout.addWidget(plot_info_splitter, stretch=1)

        self._on_results_processing_tab_changed(
            self.results_processing_tabs.currentIndex()
        )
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
            self._save_results_config_to_state()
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
            self._apply_results_config_to_ui()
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
        self._refresh_results_tab()
        self._refresh_compare_tab()

    def _refresh_results_tab(self) -> None:
        self.results_dataset_combo.blockSignals(True)
        self.results_dataset_combo.clear()

        current_idx = -1
        for idx, dataset in enumerate(self.state.datasets):
            self.results_dataset_combo.addItem(dataset["name"], dataset["id"])
            if dataset["id"] == self.state.current_dataset_id:
                current_idx = idx

        if current_idx >= 0:
            self.results_dataset_combo.setCurrentIndex(current_idx)

        self.results_dataset_combo.blockSignals(False)

        self._refresh_results_channel_combo()

        if not self.state.datasets:
            self.statusBar().showMessage("No dataset available")
            self.results_info.clear()
            self.results_figure.clear()
            self.results_canvas.draw()
        
        if getattr(self.state, "results_config", None):
            self._apply_results_config_to_ui()

    def _refresh_results_channel_combo(self) -> None:
        self.results_channel_combo.blockSignals(True)
        self.results_channel_combo.clear()

        dataset_id = self.results_dataset_combo.currentData()
        channel_type = self.results_channel_type_combo.currentText()

        if dataset_id is None:
            self.results_channel_combo.blockSignals(False)
            return

        ds = None
        for dataset in self.state.datasets:
            if dataset["id"] == dataset_id:
                ds = dataset
                break

        if ds is None:
            self.results_channel_combo.blockSignals(False)
            return

        cfg = self.state.analysis_config.get(ds["id"])
        if not cfg:
            self.results_channel_combo.addItem("<no analysis config>", None)
            self.results_channel_combo.blockSignals(False)
            return

        try:
            channels = get_available_stft_channels(
                dataset=ds,
                dataset_cfg=cfg,
                channel_type=channel_type,
            )
        except Exception:
            channels = []

        self.results_channel_combo.addItem("<all mapped channels>", "all")

        for idx, ch in enumerate(channels):
            label = f"{ch['signal_key']} | {ch['name']}"
            self.results_channel_combo.addItem(label, idx)

        self.results_channel_combo.blockSignals(False)

    def _parse_optional_float_from_text(self, text: str):
        text = text.strip()
        if text == "":
            return None
        return float(text)

    def _read_results_limits(self) -> dict:
        return {
            "rpm_min": self._parse_optional_float_from_text(self.results_rpm_min.text()),
            "rpm_max": self._parse_optional_float_from_text(self.results_rpm_max.text()),
            "freq_min": self._parse_optional_float_from_text(self.results_freq_min.text()),
            "freq_max": self._parse_optional_float_from_text(self.results_freq_max.text()),
            "amp_min": self._parse_optional_float_from_text(self.results_amp_min.text()),
            "amp_max": self._parse_optional_float_from_text(self.results_amp_max.text()),
            "color_mode": self.results_color_mode_combo.currentData(),
        }

    def _read_order_cut_limits(self) -> dict:
        return {
            "x_min": self._parse_optional_float_from_text(self.results_order_x_min.text()),
            "x_max": self._parse_optional_float_from_text(self.results_order_x_max.text()),
            "y_min": self._parse_optional_float_from_text(self.results_order_y_min.text()),
            "y_max": self._parse_optional_float_from_text(self.results_order_y_max.text()),
        }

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

        self._populate_speed_signal_combo(ds)
        self._load_analysis_fields_from_state(ds)
        self._update_speed_mode_fields()

        if not ds:
            self.analysis_status.setText("No dataset selected")
            self.analysis_summary.clear()
            return

        mapped = collect_mapped_channels(ds)
        validation_errors = validate_analysis_inputs(ds)
        analysis_cfg = self.state.analysis_config.get(ds["id"])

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
        else:
            lines.append("Validation:")
            lines.append("- dataset mapping looks usable")
            lines.append("")

        lines.append("Stored analysis config:")
        if analysis_cfg:
            tw = analysis_cfg.get("time_window", {})
            proc = analysis_cfg.get("processing", {})
            speed = analysis_cfg.get("speed_source", {})

            lines.append(
                f"- time window: mode={tw.get('mode')} start={tw.get('start_s')} end={tw.get('end_s')}"
            )
            lines.append(
                f"- processing: target_fs={proc.get('target_fs')} dt={proc.get('dt')} overlap={proc.get('overlap')}"
            )
            lines.append(
                f"- speed source: signal={speed.get('signal_key')} mode={speed.get('mode')} "
                f"fs_override={speed.get('fs_override')} ppr={speed.get('pulses_per_rev')} "
                f"threshold={speed.get('ttl_threshold')} edge={speed.get('edge')} "
                f"min_pulse_distance_s={speed.get('min_pulse_distance_s')} "
                f"smooth_window={speed.get('smooth_window')}"
            )
        else:
            lines.append("- none")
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

    # =========================================================
    # EVENTS
    # =========================================================

    def _on_dataset_selected(self, current, _):
        if not current:
            return

        self.state.current_dataset_id = current.data(Qt.UserRole)
        self._refresh_signals()
        self._refresh_mapping_tab()
        self._refresh_analysis_tab()
        self._refresh_results_tab()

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
        self._refresh_analysis_tab()
        self._refresh_results_tab()

    def _on_analysis_dataset_changed(self, index: int) -> None:
        dataset_id = self.analysis_dataset_combo.currentData()
        if dataset_id is None:
            return

        self.state.current_dataset_id = dataset_id
        self._refresh_datasets()
        self._refresh_signals()
        self._refresh_mapping_tab()
        self._refresh_analysis_tab()
        self._refresh_results_tab()

    def _on_speed_mode_changed(self, index: int) -> None:
        self._update_speed_mode_fields()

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
    # ANALYSIS CONFIG
    # =========================================================

    def _parse_float_or_none(self, widget: QLineEdit):
        text = widget.text().strip()
        if text == "":
            return None
        return float(text)

    def _populate_speed_signal_combo(self, dataset: dict | None) -> None:
        self.analysis_speed_signal.blockSignals(True)
        self.analysis_speed_signal.clear()
        self.analysis_speed_signal.addItem("<none>", None)

        if dataset:
            mapped = collect_mapped_channels(dataset)
            tacho_candidates = mapped["tacho"]

            for ch in tacho_candidates:
                label = f"{ch['signal_key']} | {ch['name']}"
                self.analysis_speed_signal.addItem(label, ch["signal_key"])

        self.analysis_speed_signal.blockSignals(False)

    def _update_speed_mode_fields(self) -> None:
        mode = self.analysis_speed_mode.currentData()
        is_ttl = mode == "ttl_pulse"

        self.analysis_pulses_per_rev.setEnabled(is_ttl)
        self.analysis_ttl_threshold.setEnabled(is_ttl)
        self.analysis_ttl_edge.setEnabled(is_ttl)
        self.analysis_ttl_min_pulse_distance.setEnabled(is_ttl)
        self.analysis_ttl_smooth_window.setEnabled(is_ttl)

    def _store_analysis_config(self) -> None:
        ds = self._get_current_dataset()
        if not ds:
            QMessageBox.information(self, "Analysis config", "No dataset selected.")
            return

        try:
            t_start = self._parse_float_or_none(self.analysis_t_start)
            t_end = self._parse_float_or_none(self.analysis_t_end)
            target_fs = float(self.analysis_target_fs.text().strip())
            dt = float(self.analysis_dt.text().strip())
            overlap = float(self.analysis_overlap.text().strip())

            speed_signal_key = self.analysis_speed_signal.currentData()
            speed_mode = self.analysis_speed_mode.currentData()
            speed_fs_override = self._parse_float_or_none(self.analysis_speed_fs_override)
            pulses_per_rev = self._parse_float_or_none(self.analysis_pulses_per_rev)
            ttl_threshold = self._parse_float_or_none(self.analysis_ttl_threshold)
            ttl_edge = self.analysis_ttl_edge.currentText().strip()
            ttl_min_pulse_distance_s = self._parse_float_or_none(self.analysis_ttl_min_pulse_distance)

            smooth_text = self.analysis_ttl_smooth_window.text().strip()
            ttl_smooth_window = 1 if smooth_text == "" else int(smooth_text)
        except ValueError as exc:
            QMessageBox.critical(
                self,
                "Invalid parameters",
                f"One or more analysis parameters are not valid numbers.\n\n{exc}",
            )
            return

        errors = validate_manual_time_window(t_start, t_end)

        if target_fs <= 0:
            errors.append("Target fs must be > 0.")
        if dt <= 0:
            errors.append("dt must be > 0.")
        if not (0 <= overlap < 1):
            errors.append("Overlap must be in [0, 1).")

        errors.extend(
            validate_speed_source_config(
                speed_signal_key=speed_signal_key,
                speed_mode=speed_mode,
                speed_fs_override=speed_fs_override,
                pulses_per_rev=pulses_per_rev,
                ttl_threshold=ttl_threshold,
                ttl_edge=ttl_edge,
                ttl_min_pulse_distance_s=ttl_min_pulse_distance_s,
                ttl_smooth_window=ttl_smooth_window,
            )
        )

        if errors:
            QMessageBox.critical(
                self,
                "Invalid analysis config",
                "\n".join(f"- {err}" for err in errors),
            )
            return

        self.state.analysis_config[ds["id"]] = build_dataset_analysis_config(
            dataset_id=ds["id"],
            t_start=t_start,
            t_end=t_end,
            target_fs=target_fs,
            dt=dt,
            overlap=overlap,
            speed_signal_key=speed_signal_key,
            speed_mode=speed_mode,
            speed_fs_override=speed_fs_override,
            pulses_per_rev=pulses_per_rev,
            ttl_threshold=ttl_threshold,
            ttl_edge=ttl_edge,
            ttl_min_pulse_distance_s=ttl_min_pulse_distance_s,
            ttl_smooth_window=ttl_smooth_window,
        )

        self._refresh_analysis_tab()

        QMessageBox.information(
            self,
            "Analysis config saved",
            f"Analysis configuration stored for dataset '{ds['name']}'.",
        )

    def _load_analysis_fields_from_state(self, dataset: dict | None) -> None:
        if not dataset:
            self.analysis_t_start.setText("")
            self.analysis_t_end.setText("")
            self.analysis_target_fs.setText("25600")
            self.analysis_dt.setText("0.4")
            self.analysis_overlap.setText("0.5")
            self.analysis_speed_signal.setCurrentIndex(0)
            self.analysis_speed_mode.setCurrentIndex(0)
            self.analysis_speed_fs_override.setText("")
            self.analysis_pulses_per_rev.setText("")
            self.analysis_ttl_threshold.setText("2.5")
            self.analysis_ttl_edge.setCurrentText("rising")
            self.analysis_ttl_min_pulse_distance.setText("")
            self.analysis_ttl_smooth_window.setText("1")
            return

        cfg = self.state.analysis_config.get(dataset["id"])
        if not cfg:
            self.analysis_t_start.setText("")
            self.analysis_t_end.setText("")
            self.analysis_target_fs.setText("25600")
            self.analysis_dt.setText("0.4")
            self.analysis_overlap.setText("0.5")
            self._prefill_speed_signal_from_mapping(dataset)
            self.analysis_speed_mode.setCurrentIndex(0)
            self.analysis_speed_fs_override.setText("")
            self.analysis_pulses_per_rev.setText("")
            self.analysis_ttl_threshold.setText("2.5")
            self.analysis_ttl_edge.setCurrentText("rising")
            self.analysis_ttl_min_pulse_distance.setText("")
            self.analysis_ttl_smooth_window.setText("1")
            return

        tw = cfg.get("time_window", {})
        proc = cfg.get("processing", {})
        speed = cfg.get("speed_source", {})

        self.analysis_t_start.setText("" if tw.get("start_s") is None else str(tw.get("start_s")))
        self.analysis_t_end.setText("" if tw.get("end_s") is None else str(tw.get("end_s")))
        self.analysis_target_fs.setText(str(proc.get("target_fs", 25600)))
        self.analysis_dt.setText(str(proc.get("dt", 0.4)))
        self.analysis_overlap.setText(str(proc.get("overlap", 0.5)))

        signal_key = speed.get("signal_key")
        idx = self.analysis_speed_signal.findData(signal_key)
        self.analysis_speed_signal.setCurrentIndex(0 if idx < 0 else idx)

        mode = speed.get("mode", "rpm_direct")
        mode_idx = self.analysis_speed_mode.findData(mode)
        self.analysis_speed_mode.setCurrentIndex(0 if mode_idx < 0 else mode_idx)

        self.analysis_speed_fs_override.setText(
            "" if speed.get("fs_override") is None else str(speed.get("fs_override"))
        )
        self.analysis_pulses_per_rev.setText(
            "" if speed.get("pulses_per_rev") is None else str(speed.get("pulses_per_rev"))
        )
        self.analysis_ttl_threshold.setText(
            "2.5" if speed.get("ttl_threshold") is None else str(speed.get("ttl_threshold"))
        )
        self.analysis_ttl_edge.setCurrentText(speed.get("edge", "rising"))
        self.analysis_ttl_min_pulse_distance.setText(
            "" if speed.get("min_pulse_distance_s") is None else str(speed.get("min_pulse_distance_s"))
        )
        self.analysis_ttl_smooth_window.setText(str(speed.get("smooth_window", 1)))

    def _prefill_speed_signal_from_mapping(self, dataset: dict) -> None:
        mapped = collect_mapped_channels(dataset)
        if len(mapped["tacho"]) == 1:
            signal_key = mapped["tacho"][0]["signal_key"]
            idx = self.analysis_speed_signal.findData(signal_key)
            self.analysis_speed_signal.setCurrentIndex(0 if idx < 0 else idx)
        else:
            self.analysis_speed_signal.setCurrentIndex(0)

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
    

    def _preview_rpm(self) -> None:
        ds = self._get_current_dataset()
        if not ds:
            QMessageBox.warning(self, "RPM preview", "No dataset selected")
            return

        cfg = self.state.analysis_config.get(ds["id"])
        if not cfg:
            QMessageBox.warning(self, "RPM preview", "No analysis config found")
            return

        try:
            from app.workflows.analysis_input_builder import _extract_speed_from_config

            speed = _extract_speed_from_config(ds, cfg)

            rpm = speed["samples"]
            t = speed["time"]

        except Exception as exc:
            QMessageBox.critical(self, "RPM preview error", str(exc))
            return

        # ---- plot window ----
        win = QWidget()
        win.setWindowTitle("RPM preview")
        layout = QVBoxLayout(win)

        fig = Figure(figsize=(6, 4))
        canvas = FigureCanvas(fig)
        ax = fig.add_subplot(111)

        ax.plot(t, rpm)

        # --- vertical lines for selected time window ---
        tw = cfg.get("time_window", {})

        start_s = tw.get("start_s")
        end_s = tw.get("end_s")

        if start_s is not None:
            ax.axvline(
                start_s,
                color="green",
                linestyle="--",
                linewidth=2,
                label="Start"
            )

        if end_s is not None:
            ax.axvline(
                end_s,
                color="red",
                linestyle="--",
                linewidth=2,
                label="End"
            )

        ax.set_title("RPM vs Time")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("RPM")
        ax.grid(True)

        if start_s is not None or end_s is not None:
            ax.legend()

        layout.addWidget(canvas)

        win.resize(800, 500)
        win.show()

        # importante per evitare garbage collection
        self._rpm_windows = getattr(self, "_rpm_windows", [])
        self._rpm_windows.append(win)



    def _run_stft_preview(self) -> None:
        dataset_id = self.results_dataset_combo.currentData()
        if dataset_id is None:
            QMessageBox.warning(self, "STFT", "No dataset selected")
            return

        ds = None
        for dataset in self.state.datasets:
            if dataset["id"] == dataset_id:
                ds = dataset
                break

        if ds is None:
            QMessageBox.warning(self, "STFT", "Dataset not found")
            return

        cfg = self.state.analysis_config.get(ds["id"])
        if not cfg:
            QMessageBox.warning(self, "STFT", "No analysis config stored for this dataset")
            return

        try:
            channel_type = self.results_channel_type_combo.currentText()
            selected = self.results_channel_combo.currentData()
            limits = self._read_results_limits()
            y_axis_mode = self.results_y_axis_combo.currentData()

            if selected == "all":
                outs = run_stft_for_all_channels(
                    dataset=ds,
                    dataset_cfg=cfg,
                    channel_type=channel_type,
                    y_axis_mode=y_axis_mode,
                )
            else:
                if selected is None:
                    QMessageBox.warning(self, "STFT", "No channel selected")
                    return

                outs = [
                    run_stft_for_channel(
                        dataset=ds,
                        dataset_cfg=cfg,
                        channel_type=channel_type,
                        channel_index=int(selected),
                        y_axis_mode=y_axis_mode,
                    )
                ]

        except Exception as exc:
            QMessageBox.critical(self, "STFT error", str(exc))
            return

        self._plot_stft_results(outs, limits)

    def _plot_stft_results(self, outs: list[dict], limits: dict) -> None:
        if not outs:
            QMessageBox.warning(self, "STFT", "No STFT results to plot")
            return

        self.results_figure.clear()

        n = len(outs)

        if n == 1:
            ncols = 1
        elif n <= 4:
            ncols = 2
        else:
            ncols = 3

        nrows = int(np.ceil(n / ncols))

        axes = []
        for i, out in enumerate(outs):
            ax = self.results_figure.add_subplot(nrows, ncols, i + 1)
            axes.append(ax)

            f = out["f"]
            y_axis = out["y_axis"]
            y_label = out.get("y_axis_label", "Y")
            S = out["S"]
            ch = out["channel_info"]

            color_mode = limits.get("color_mode", "full")

            if color_mode == "full":
                vmin = np.nanmin(S)
                vmax = np.nanmax(S)

            elif color_mode == "p99":
                vmin = np.nanpercentile(S, 1)
                vmax = np.nanpercentile(S, 99)

            else:  # manual
                vmin = limits["amp_min"]
                vmax = limits["amp_max"]

            mesh = ax.pcolormesh(
                f,
                y_axis,
                S,
                shading="auto",
                cmap="jet",
                vmin=vmin,
                vmax=vmax,
            )

            ax.set_title(f"{ch['signal_key']} | {ch['name']}")
            ax.set_ylabel(y_label)

            if limits["freq_min"] is not None or limits["freq_max"] is not None:
                ax.set_xlim(
                    left=limits["freq_min"] if limits["freq_min"] is not None else np.nanmin(f),
                    right=limits["freq_max"] if limits["freq_max"] is not None else np.nanmax(f),
                )

            if limits["rpm_min"] is not None or limits["rpm_max"] is not None:
                ax.set_ylim(
                    bottom=limits["rpm_min"] if limits["rpm_min"] is not None else np.nanmin(y_axis),
                    top=limits["rpm_max"] if limits["rpm_max"] is not None else np.nanmax(y_axis),
                )

            cbar = self.results_figure.colorbar(mesh, ax=ax)
            cbar.set_label(out.get("amplitude_label", "Amplitude"))

            try:
                overlay_orders = parse_orders(self.results_stft_overlay_orders.text())
            except Exception:
                overlay_orders = []

            if overlay_orders:
                n_orders = max(len(overlay_orders), 1)
                gray_levels = np.linspace(0.1, 0.8, n_orders)
                order_colors = [(g, g, g) for g in gray_levels]

                if out.get("y_axis_mode") == "rpm":
                    rpm_for_overlay = y_axis

                    for i_order, order in enumerate(overlay_orders):
                        freq_line = order * rpm_for_overlay / 60.0
                        ax.plot(
                            freq_line,
                            rpm_for_overlay,
                            linestyle="--",
                            linewidth=1.3,
                            color=order_colors[i_order % len(order_colors)],
                            label=f"{order:g}X",
                        )

                elif out.get("y_axis_mode") == "time":
                    rpm_for_overlay = out.get("rpm_stft")
                    t_for_overlay = out.get("t_stft")

                    if rpm_for_overlay is not None and t_for_overlay is not None:
                        for i_order, order in enumerate(overlay_orders):
                            freq_line = order * rpm_for_overlay / 60.0
                            ax.plot(
                                freq_line,
                                t_for_overlay,
                                linestyle="--",
                                linewidth=1.3,
                                color=order_colors[i_order % len(order_colors)],
                                label=f"{order:g}X",
                            )

            if overlay_orders:
                ax.legend(fontsize=8)

        axes[-1].set_xlabel("Frequency [Hz]")

        self.results_figure.tight_layout()
        self.results_canvas.draw()
        

        lines = [
            f"STFT completed",
            f"Channels plotted: {n}",
            "",
        ]

        for out in outs:
            ch = out["channel_info"]
            S = out["S"]
            lines.extend([
                f"Signal key: {ch['signal_key']}",
                f"Name: {ch['name']}",
                f"Type: {ch['channel_type']}",
                f"Unit: {ch['unit']}",
                f"Group: {ch['group']}",
                f"Axis: {ch['axis']}",
                f"Scaling: {out.get('scaling')}",
                f"Y axis: {out.get('y_axis_label')}",
                f"Amplitude label: {out.get('amplitude_label')}",
                f"STFT shape: {S.shape}",
                "",
            ])

        self.results_info.setPlainText("\n".join(lines))
        self.statusBar().showMessage("STFT completed")

        self.state.last_results = {
            "type": "stft",
            "data": outs,
        }


    def _run_order_cut_preview(self) -> None:
        dataset_id = self.results_dataset_combo.currentData()
        if dataset_id is None:
            QMessageBox.warning(self, "Order Cut", "No dataset selected")
            return

        ds = None
        for dataset in self.state.datasets:
            if dataset["id"] == dataset_id:
                ds = dataset
                break

        if ds is None:
            QMessageBox.warning(self, "Order Cut", "Dataset not found")
            return

        cfg = self.state.analysis_config.get(ds["id"])
        if not cfg:
            QMessageBox.warning(self, "Order Cut", "No analysis config stored for this dataset")
            return

        try:
            channel_type = self.results_channel_type_combo.currentText()
            selected = self.results_channel_combo.currentData()

            orders = parse_orders(self.results_orders.text())
            bandwidth_order = float(self.results_order_bandwidth.text().strip())
            y_axis_mode = self.results_y_axis_combo.currentData()

            if selected == "all":
                outs = run_order_cuts_for_all_channels(
                    dataset=ds,
                    dataset_cfg=cfg,
                    channel_type=channel_type,
                    orders=orders,
                    bandwidth_order=bandwidth_order,
                )
            else:
                if selected is None:
                    QMessageBox.warning(self, "Order Cut", "No channel selected")
                    return

                outs = [
                    run_order_cuts_for_channel(
                        dataset=ds,
                        dataset_cfg=cfg,
                        channel_type=channel_type,
                        channel_index=int(selected),
                        orders=orders,
                        bandwidth_order=bandwidth_order,
                    )
                ]

            limits = self._read_order_cut_limits()

        except Exception as exc:
            QMessageBox.critical(self, "Order Cut error", str(exc))
            return

        self._plot_order_cut_results(outs, y_axis_mode, limits)
    

    def _export_last_results(self) -> None:
        last = getattr(self.state, "last_results", None)

        if not last:
            QMessageBox.warning(self, "Export", "No results available to export.")
            return

        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export last results",
            "",
            "NPZ files (*.npz);;CSV files (*.csv)",
        )

        if not path:
            return

        try:
            if path.lower().endswith(".npz"):
                self._export_last_results_npz(path, last)
            elif path.lower().endswith(".csv"):
                self._export_last_results_csv(path, last)
            else:
                path = path + ".npz"
                self._export_last_results_npz(path, last)

        except Exception as exc:
            QMessageBox.critical(self, "Export error", str(exc))
            return

        QMessageBox.information(self, "Export", f"Results exported to:\n{path}")


    def _export_last_results_npz(self, path: str, last: dict) -> None:
        arrays = {}
        result_type = last.get("type")
        data = last.get("data", [])

        arrays["result_type"] = np.array(result_type)

        if result_type == "stft":
            for i, out in enumerate(data):
                prefix = f"ch{i}"
                ch = out["channel_info"]
                arrays[f"{prefix}_signal_key"] = np.array(ch["signal_key"])
                arrays[f"{prefix}_name"] = np.array(ch["name"])
                arrays[f"{prefix}_f"] = out["f"]
                arrays[f"{prefix}_y_axis"] = out["y_axis"]
                arrays[f"{prefix}_S"] = out["S"]

        elif result_type == "order_cut":
            for i, out in enumerate(data):
                prefix = f"ch{i}"
                ch = out["channel_info"]
                arrays[f"{prefix}_signal_key"] = np.array(ch["signal_key"])
                arrays[f"{prefix}_name"] = np.array(ch["name"])

                for j, order_result in enumerate(out["orders"]):
                    oprefix = f"{prefix}_order{j}"
                    arrays[f"{oprefix}_order"] = np.array(order_result["order"])
                    arrays[f"{oprefix}_x_rpm"] = order_result["x_rpm"]
                    arrays[f"{oprefix}_x_time"] = order_result["x_time"]
                    arrays[f"{oprefix}_y"] = order_result["y"]

        np.savez(path, **arrays)


    def _export_last_results_csv(self, path: str, last: dict) -> None:
        result_type = last.get("type")
        data = last.get("data", [])

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            if result_type == "order_cut":
                writer.writerow(["channel", "name", "order", "x_rpm", "x_time", "amplitude"])

                for out in data:
                    ch = out["channel_info"]

                    for order_result in out["orders"]:
                        for xr, xt, y in zip(
                            order_result["x_rpm"],
                            order_result["x_time"],
                            order_result["y"],
                        ):
                            writer.writerow([
                                ch["signal_key"],
                                ch["name"],
                                order_result["order"],
                                xr,
                                xt,
                                y,
                            ])

            elif result_type == "stft":
                writer.writerow(["channel", "name", "frequency_hz", "y_axis", "amplitude"])

                for out in data:
                    ch = out["channel_info"]
                    f_axis = out["f"]
                    y_axis = out["y_axis"]
                    S = out["S"]

                    for iy, yv in enumerate(y_axis):
                        for ix, fv in enumerate(f_axis):
                            writer.writerow([
                                ch["signal_key"],
                                ch["name"],
                                fv,
                                yv,
                                S[iy, ix],
                            ])


    def _plot_order_cut_results(self, outs: list[dict], y_axis_mode: str, limits: dict) -> None:
        if not outs:
            QMessageBox.warning(self, "Order Cut", "No results to plot")
            return

        self.results_figure.clear()


        n = len(outs)

        if n == 1:
            ncols = 1
        elif n <= 4:
            ncols = 2
        else:
            ncols = 3

        nrows = int(np.ceil(n / ncols))

        amplitude_label = "Amplitude"

        if y_axis_mode == "rpm":
            x_label = "RPM"
        elif y_axis_mode == "time":
            x_label = "Time [s]"
        elif y_axis_mode == "frequency":
            x_label = "Frequency [Hz]"
        else:
            x_label = "RPM"

        for i, out in enumerate(outs):
            ch = out["channel_info"]
            ax = self.results_figure.add_subplot(nrows, ncols, i + 1)

            for order_result in out["orders"]:
                if y_axis_mode == "time":
                    x = order_result["x_time"]
                elif y_axis_mode == "frequency":
                    x = order_result["order"] * order_result["x_rpm"] / 60.0
                else:
                    x = order_result["x_rpm"]

                y = order_result["y"]
                amplitude_label = order_result["amplitude_label"]

                ax.plot(x, y, label=f"{order_result['order']:g}X")

            ax.set_title(f"{ch['signal_key']} | {ch['name']}")
            ax.set_xlabel(x_label)
            ax.set_ylabel(amplitude_label)
            ax.grid(True)
            ax.legend(fontsize=8)

            if limits["x_min"] is not None or limits["x_max"] is not None:
                ax.set_xlim(
                    left=limits["x_min"] if limits["x_min"] is not None else None,
                    right=limits["x_max"] if limits["x_max"] is not None else None,
                )

            if limits["y_min"] is not None or limits["y_max"] is not None:
                ax.set_ylim(
                    bottom=limits["y_min"] if limits["y_min"] is not None else None,
                    top=limits["y_max"] if limits["y_max"] is not None else None,
                )

        self.results_figure.tight_layout()
        self.results_canvas.draw()

        lines = [
            "Order cut completed",
            f"Channels plotted: {len(outs)}",
            f"X axis: {x_label}",
            "",
        ]

        for out in outs:
            ch = out["channel_info"]
            lines.extend([
                f"Signal key: {ch['signal_key']}",
                f"Name: {ch['name']}",
                f"Type: {ch['channel_type']}",
                f"Unit: {ch['unit']}",
                f"Group: {ch['group']}",
                f"Axis: {ch['axis']}",
                "Orders:",
            ])

            for order_result in out["orders"]:
                lines.append(
                    f"- {order_result['order']:g}X | points={len(order_result['y'])} | scaling={order_result['scaling']}"
                )

            lines.append("")

        self.results_info.setPlainText("\n".join(lines))
        self.statusBar().showMessage("Order cut completed")

        self.state.last_results = {
            "type": "order_cut",
            "data": outs,
            "x_axis_mode": y_axis_mode,
        }


    def _plot_compare_order_cut_results(self, outs: list[dict], y_axis_mode: str, limits: dict) -> None:
        self.results_figure.clear()

        ax = self.results_figure.add_subplot(111)

        if y_axis_mode == "rpm":
            x_label = "RPM"
        elif y_axis_mode == "time":
            x_label = "Time [s]"
        elif y_axis_mode == "frequency":
            x_label = "Frequency [Hz]"
        else:
            x_label = "RPM"

        amplitude_label = "Amplitude"

        for out in outs:
            dataset_name = out.get("dataset_name", "dataset")

            for order_result in out["orders"]:
                if y_axis_mode == "time":
                    x = order_result["x_time"]
                elif y_axis_mode == "frequency":
                    x = order_result["order"] * order_result["x_rpm"] / 60.0
                else:
                    x = order_result["x_rpm"]

                y = order_result["y"]
                amplitude_label = order_result["amplitude_label"]

                ax.plot(
                    x,
                    y,
                    label=f"{dataset_name} - {order_result['order']:g}X",
                )

        first_ch = outs[0]["channel_info"]
        compare_title = f"{first_ch.get('group') or 'group'} {first_ch.get('axis') or ''}".strip()
        ax.set_title(f"Compare Order Cut - {compare_title}")
        ax.set_xlabel(x_label)
        ax.set_ylabel(amplitude_label)
        ax.grid(True)
        ax.legend(fontsize=8)

        if limits["x_min"] is not None or limits["x_max"] is not None:
            ax.set_xlim(
                left=limits["x_min"] if limits["x_min"] is not None else None,
                right=limits["x_max"] if limits["x_max"] is not None else None,
            )

        if limits["y_min"] is not None or limits["y_max"] is not None:
            ax.set_ylim(
                bottom=limits["y_min"] if limits["y_min"] is not None else None,
                top=limits["y_max"] if limits["y_max"] is not None else None,
            )

        self.results_figure.tight_layout()
        self.results_canvas.draw()

        lines = [
            "Compare order cut completed",
            f"Datasets compared: {len(outs)}",
            f"X axis: {x_label}",
            "",
        ]

        for out in outs:
            ch = out["channel_info"]
            lines.extend([
                f"Dataset: {out.get('dataset_name')}",
                f"Signal key: {ch['signal_key']}",
                f"Name: {ch['name']}",
                f"Type: {ch['channel_type']}",
                f"Group: {ch['group']}",
                f"Axis: {ch['axis']}",
                "",
            ])

        self.results_info.setPlainText("\n".join(lines))
        self.statusBar().showMessage("Compare order cut completed")

        self.state.last_results = {
            "type": "compare_order_cut",
            "data": outs,
            "x_axis_mode": y_axis_mode,
        }


    def _run_compare_order_cut(self) -> None:
        try:
            channel_type = self.results_channel_type_combo.currentText()
            selected = self.results_channel_combo.currentData()

            if selected is None or selected == "all":
                QMessageBox.warning(
                    self,
                    "Compare Order Cut",
                    "Select one reference channel, not ALL."
                )
                return

            orders = parse_orders(self.results_orders.text())
            bandwidth_order = float(self.results_order_bandwidth.text().strip())
            y_axis_mode = self.results_y_axis_combo.currentData()
            limits = self._read_order_cut_limits()

            outs = run_compare_order_cut(
                datasets=self.state.datasets,
                analysis_config=self.state.analysis_config,
                channel_type=channel_type,
                reference_channel_index=int(selected),
                orders=orders,
                bandwidth_order=bandwidth_order,
            )

            if not outs:
                QMessageBox.warning(
                    self,
                    "Compare Order Cut",
                    "No matching datasets/channels found."
                )
                return

        except Exception as exc:
            QMessageBox.critical(self, "Compare Order Cut error", str(exc))
            return

        self._plot_compare_order_cut_results(outs, y_axis_mode, limits)


    def _save_current_figure(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save current figure",
            "",
            "PNG files (*.png);;JPEG files (*.jpg);;PDF files (*.pdf);;SVG files (*.svg)",
        )

        if not path:
            return

        old_size = self.results_figure.get_size_inches().copy()

        try:
            try:
                w = float(self.results_fig_width.text().strip())
                h = float(self.results_fig_height.text().strip())

                if w > 0 and h > 0:
                    self.results_figure.set_size_inches(w, h, forward=False)
            except Exception:
                pass

            self.results_figure.savefig(
                path,
                dpi=300,
                bbox_inches="tight",
            )

            self.results_figure.set_size_inches(old_size, forward=False)
            self.results_canvas.draw_idle()

        except Exception as exc:
            self.results_figure.set_size_inches(old_size, forward=False)
            self.results_canvas.draw_idle()

            QMessageBox.critical(self, "Save figure error", str(exc))
            return

        QMessageBox.information(self, "Save figure", f"Figure saved to:\n{path}")

    def _run_compare_stft(self) -> None:
        try:
            channel_type = self.results_channel_type_combo.currentText()
            selected = self.results_channel_combo.currentData()

            if selected is None or selected == "all":
                QMessageBox.warning(
                    self,
                    "Compare STFT",
                    "Select one reference channel, not ALL."
                )
                return

            y_axis_mode = self.results_y_axis_combo.currentData()
            limits = self._read_results_limits()

            outs = run_compare_stft(
                datasets=self.state.datasets,
                analysis_config=self.state.analysis_config,
                channel_type=channel_type,
                reference_channel_index=int(selected),
                y_axis_mode=y_axis_mode,
            )

            if not outs:
                QMessageBox.warning(
                    self,
                    "Compare STFT",
                    "No matching datasets/channels found."
                )
                return

        except Exception as exc:
            QMessageBox.critical(self, "Compare STFT error", str(exc))
            return

        self._plot_compare_stft_results(outs, limits)

    def _plot_compare_stft_results(self, outs: list[dict], limits: dict) -> None:
        if not outs:
            QMessageBox.warning(self, "Compare STFT", "No results to plot")
            return

        self.results_figure.clear()

        n = len(outs)

        if n == 1:
            ncols = 1
        elif n <= 4:
            ncols = 2
        else:
            ncols = 3

        nrows = int(np.ceil(n / ncols))

        first_ch = outs[0]["channel_info"]
        compare_title = f"{first_ch.get('group') or 'group'} {first_ch.get('axis') or ''}".strip()

        color_mode = limits.get("color_mode", "full")

        if color_mode == "manual":
            global_vmin = limits["amp_min"]
            global_vmax = limits["amp_max"]
        elif color_mode == "p99":
            all_values = np.concatenate([out["S"].ravel() for out in outs])
            global_vmin = np.nanpercentile(all_values, 1)
            global_vmax = np.nanpercentile(all_values, 99)
        else:
            all_values = np.concatenate([out["S"].ravel() for out in outs])
            global_vmin = np.nanmin(all_values)
            global_vmax = np.nanmax(all_values)

        for i, out in enumerate(outs):
            ax = self.results_figure.add_subplot(nrows, ncols, i + 1)

            f = out["f"]
            y_axis = out["y_axis"]
            S = out["S"]
            dataset_name = out.get("dataset_name", "dataset")
            
            mesh = ax.pcolormesh(
                f,
                y_axis,
                S,
                shading="auto",
                cmap="jet",
                vmin=global_vmin,
                vmax=global_vmax,
            )

            ax.set_title(dataset_name)
            ax.set_xlabel("Frequency [Hz]")
            ax.set_ylabel(out.get("y_axis_label", "Y"))

            if limits["freq_min"] is not None or limits["freq_max"] is not None:
                ax.set_xlim(
                    left=limits["freq_min"] if limits["freq_min"] is not None else np.nanmin(f),
                    right=limits["freq_max"] if limits["freq_max"] is not None else np.nanmax(f),
                )

            if limits["rpm_min"] is not None or limits["rpm_max"] is not None:
                ax.set_ylim(
                    bottom=limits["rpm_min"] if limits["rpm_min"] is not None else np.nanmin(y_axis),
                    top=limits["rpm_max"] if limits["rpm_max"] is not None else np.nanmax(y_axis),
                )
            # ==========================================
            # OVERLAY ORDERS
            # ==========================================
            overlay_orders = []

            try:
                overlay_text = getattr(
                    self,
                    "_active_stft_overlay_orders_text",
                    None,
                ) or self.results_stft_overlay_orders.text()

                overlay_orders = parse_orders(overlay_text)
            except Exception:
                overlay_orders = []

            if overlay_orders:
                # grayscale colors for orders
                n_orders = max(len(overlay_orders), 1)

                gray_levels = np.linspace(0.1, 0.8, n_orders)

                order_colors = [
                    (g, g, g) for g in gray_levels
                ]

                if out.get("y_axis_mode") == "rpm":
                    rpm_for_overlay = y_axis

                    for i_order, order in enumerate(overlay_orders):
                        freq_line = order * rpm_for_overlay / 60.0

                        ax.plot(
                            freq_line,
                            rpm_for_overlay,
                            linestyle="--",
                            linewidth=1.3,
                            color=order_colors[i_order % len(order_colors)],
                            label=f"{order:g}X",
                        )

                elif out.get("y_axis_mode") == "time":
                    rpm_for_overlay = out.get("rpm_stft")
                    t_for_overlay = out.get("t_stft")

                    if rpm_for_overlay is not None and t_for_overlay is not None:
                        for i_order, order in enumerate(overlay_orders):
                            freq_line = order * rpm_for_overlay / 60.0

                            ax.plot(
                                freq_line,
                                t_for_overlay,
                                linestyle="--",
                                linewidth=1.3,
                                color=order_colors[i_order % len(order_colors)],
                                label=f"{order:g}X",
                            )

                ax.legend(fontsize=8)
            cbar = self.results_figure.colorbar(mesh, ax=ax)
            cbar.set_label(out.get("amplitude_label", "Amplitude"))

        self.results_figure.suptitle(f"Compare STFT - {compare_title}")
        self.results_figure.tight_layout()
        self.results_canvas.draw()

        self.results_info.setPlainText(
            "\n".join([
                "Compare STFT completed",
                f"Datasets compared: {len(outs)}",
                f"Channel: {compare_title}",
            ])
        )
        self.statusBar().showMessage("Compare STFT completed")

        self.state.last_results = {
            "type": "compare_stft",
            "data": outs,
        }



    def _run_rms_band_preview(self) -> None:
        dataset_id = self.results_dataset_combo.currentData()
        if dataset_id is None:
            QMessageBox.warning(self, "RMS Band", "No dataset selected")
            return

        ds = None
        for dataset in self.state.datasets:
            if dataset["id"] == dataset_id:
                ds = dataset
                break

        if ds is None:
            QMessageBox.warning(self, "RMS Band", "Dataset not found")
            return

        cfg = self.state.analysis_config.get(ds["id"])
        if not cfg:
            QMessageBox.warning(self, "RMS Band", "No analysis config stored for this dataset")
            return

        try:
            channel_type = self.results_channel_type_combo.currentText()
            selected = self.results_channel_combo.currentData()

            bands = parse_rms_bands(self.results_rms_bands.text())
            y_axis_mode = self.results_y_axis_combo.currentData()
            limits = self._read_order_cut_limits()

            if selected == "all":
                outs = run_rms_bands_for_all_channels(
                    dataset=ds,
                    dataset_cfg=cfg,
                    channel_type=channel_type,
                    bands=bands,
                )
            else:
                if selected is None:
                    QMessageBox.warning(self, "RMS Band", "No channel selected")
                    return

                outs = [
                    run_rms_bands_for_channel(
                        dataset=ds,
                        dataset_cfg=cfg,
                        channel_type=channel_type,
                        channel_index=int(selected),
                        bands=bands,
                    )
                ]

        except Exception as exc:
            QMessageBox.critical(self, "RMS Band error", str(exc))
            return

        self._plot_rms_band_results(outs, y_axis_mode, limits)


    def _plot_rms_band_results(self, outs: list[dict], y_axis_mode: str, limits: dict) -> None:
        if not outs:
            QMessageBox.warning(self, "RMS Band", "No results to plot")
            return

        self.results_figure.clear()

        n = len(outs)

        if n == 1:
            ncols = 1
        elif n <= 4:
            ncols = 2
        else:
            ncols = 3

        nrows = int(np.ceil(n / ncols))

        x_label = "RPM" if y_axis_mode == "rpm" else "Time [s]"
        amplitude_label = "Amplitude"

        for i, out in enumerate(outs):
            ch = out["channel_info"]
            ax = self.results_figure.add_subplot(nrows, ncols, i + 1)

            for band in out["bands"]:
                x = band["x_rpm"] if y_axis_mode == "rpm" else band["x_time"]
                y = band["y"]
                amplitude_label = band["amplitude_label"]

                ax.plot(
                    x,
                    y,
                    label=f"{band['fmin']:g}-{band['fmax']:g} Hz",
                )

            ax.set_title(f"{ch['signal_key']} | {ch['name']}")
            ax.set_xlabel(x_label)
            ax.set_ylabel(amplitude_label)
            ax.grid(True)
            ax.legend(fontsize=8)

            if limits["x_min"] is not None or limits["x_max"] is not None:
                ax.set_xlim(
                    left=limits["x_min"] if limits["x_min"] is not None else None,
                    right=limits["x_max"] if limits["x_max"] is not None else None,
                )

            if limits["y_min"] is not None or limits["y_max"] is not None:
                ax.set_ylim(
                    bottom=limits["y_min"] if limits["y_min"] is not None else None,
                    top=limits["y_max"] if limits["y_max"] is not None else None,
                )

        self.results_figure.tight_layout()
        self.results_canvas.draw()

        lines = [
            "RMS band completed",
            f"Channels plotted: {len(outs)}",
            f"X axis: {x_label}",
            "",
        ]

        for out in outs:
            ch = out["channel_info"]
            lines.extend([
                f"Signal key: {ch['signal_key']}",
                f"Name: {ch['name']}",
                f"Type: {ch['channel_type']}",
                f"Unit: {ch['unit']}",
                f"Group: {ch['group']}",
                f"Axis: {ch['axis']}",
                "Bands:",
            ])

            for band in out["bands"]:
                lines.append(
                    f"- {band['fmin']:g}-{band['fmax']:g} Hz | points={len(band['y'])} | scaling={band['scaling']}"
                )

            lines.append("")

        self.results_info.setPlainText("\n".join(lines))
        self.statusBar().showMessage("RMS band completed")

        self.state.last_results = {
            "type": "rms_band",
            "data": outs,
            "x_axis_mode": y_axis_mode,
        }

    def _run_compare_rms_band(self) -> None:
        try:
            channel_type = self.results_channel_type_combo.currentText()
            selected = self.results_channel_combo.currentData()

            if selected is None or selected == "all":
                QMessageBox.warning(
                    self,
                    "Compare RMS Band",
                    "Select one reference channel, not ALL."
                )
                return

            bands = parse_rms_bands(self.results_rms_bands.text())
            y_axis_mode = self.results_y_axis_combo.currentData()
            limits = self._read_order_cut_limits()

            outs = run_compare_rms_bands(
                datasets=self.state.datasets,
                analysis_config=self.state.analysis_config,
                channel_type=channel_type,
                reference_channel_index=int(selected),
                bands=bands,
            )

            if not outs:
                QMessageBox.warning(
                    self,
                    "Compare RMS Band",
                    "No matching datasets/channels found."
                )
                return

        except Exception as exc:
            QMessageBox.critical(self, "Compare RMS Band error", str(exc))
            return

        self._plot_compare_rms_band_results(outs, y_axis_mode, limits)

    def _plot_compare_rms_band_results(self, outs: list[dict], y_axis_mode: str, limits: dict) -> None:
        if not outs:
            QMessageBox.warning(self, "Compare RMS Band", "No results to plot")
            return

        self.results_figure.clear()
        ax = self.results_figure.add_subplot(111)

        x_label = "RPM" if y_axis_mode == "rpm" else "Time [s]"
        amplitude_label = "Amplitude"

        first_ch = outs[0]["channel_info"]
        compare_title = f"{first_ch.get('group') or 'group'} {first_ch.get('axis') or ''}".strip()

        for out in outs:
            dataset_name = out.get("dataset_name", "dataset")

            for band in out["bands"]:
                x = band["x_rpm"] if y_axis_mode == "rpm" else band["x_time"]
                y = band["y"]
                amplitude_label = band["amplitude_label"]

                ax.plot(
                    x,
                    y,
                    label=f"{dataset_name} | {band['fmin']:g}-{band['fmax']:g} Hz",
                )

        ax.set_title(f"Compare RMS Band - {compare_title}")
        ax.set_xlabel(x_label)
        ax.set_ylabel(amplitude_label)
        ax.grid(True)
        ax.legend(fontsize=8)

        if limits["x_min"] is not None or limits["x_max"] is not None:
            ax.set_xlim(
                left=limits["x_min"] if limits["x_min"] is not None else None,
                right=limits["x_max"] if limits["x_max"] is not None else None,
            )

        if limits["y_min"] is not None or limits["y_max"] is not None:
            ax.set_ylim(
                bottom=limits["y_min"] if limits["y_min"] is not None else None,
                top=limits["y_max"] if limits["y_max"] is not None else None,
            )

        self.results_figure.tight_layout()
        self.results_canvas.draw()

        lines = [
            "Compare RMS band completed",
            f"Datasets compared: {len(outs)}",
            f"Channel: {compare_title}",
            f"X axis: {x_label}",
            "",
        ]

        for out in outs:
            ch = out["channel_info"]
            lines.extend([
                f"Dataset: {out.get('dataset_name')}",
                f"Signal key: {ch['signal_key']}",
                f"Name: {ch['name']}",
                f"Type: {ch['channel_type']}",
                f"Group: {ch['group']}",
                f"Axis: {ch['axis']}",
                "Bands:",
            ])

            for band in out["bands"]:
                lines.append(
                    f"- {band['fmin']:g}-{band['fmax']:g} Hz | points={len(band['y'])} | scaling={band['scaling']}"
                )

            lines.append("")

        self.results_info.setPlainText("\n".join(lines))
        self.statusBar().showMessage("Compare RMS band completed")

        self.state.last_results = {
            "type": "compare_rms_band",
            "data": outs,
            "x_axis_mode": y_axis_mode,
        }


    def _collect_results_config_from_ui(self) -> dict:
        return {
            "dataset_id": self.results_dataset_combo.currentData(),
            "channel_type": self.results_channel_type_combo.currentText(),
            "channel_index": self.results_channel_combo.currentData(),
            "axis_mode": self.results_y_axis_combo.currentData(),
            "active_results_tab": self.results_processing_tabs.currentIndex(),

            "stft": {
                "overlay_orders": self.results_stft_overlay_orders.text(),
                "color_mode": self.results_color_mode_combo.currentData(),
                "y_min": self.results_rpm_min.text(),
                "y_max": self.results_rpm_max.text(),
                "freq_min": self.results_freq_min.text(),
                "freq_max": self.results_freq_max.text(),
                "amp_min": self.results_amp_min.text(),
                "amp_max": self.results_amp_max.text(),
            },

            "order_cut": {
                "orders": self.results_orders.text(),
                "bandwidth": self.results_order_bandwidth.text(),
                "x_min": self.results_order_x_min.text(),
                "x_max": self.results_order_x_max.text(),
                "y_min": self.results_order_y_min.text(),
                "y_max": self.results_order_y_max.text(),
            },

            "rms_band": {
                "bands": self.results_rms_bands.text(),
            },
        }


    def _apply_results_config_to_ui(self) -> None:
        cfg = getattr(self.state, "results_config", {}) or {}

        dataset_id = cfg.get("dataset_id")
        if dataset_id is not None:
            idx = self.results_dataset_combo.findData(dataset_id)
            if idx >= 0:
                self.results_dataset_combo.setCurrentIndex(idx)

        channel_type = cfg.get("channel_type")
        if channel_type:
            idx = self.results_channel_type_combo.findText(channel_type)
            if idx >= 0:
                self.results_channel_type_combo.setCurrentIndex(idx)

        self._refresh_results_channel_combo()

        channel_index = cfg.get("channel_index")
        if channel_index is not None:
            idx = self.results_channel_combo.findData(channel_index)
            if idx >= 0:
                self.results_channel_combo.setCurrentIndex(idx)

        axis_mode = cfg.get("axis_mode")
        if axis_mode is not None:
            idx = self.results_y_axis_combo.findData(axis_mode)
            if idx >= 0:
                self.results_y_axis_combo.setCurrentIndex(idx)

        active_tab = cfg.get("active_results_tab")
        if active_tab is not None and 0 <= int(active_tab) < self.results_processing_tabs.count():
            self.results_processing_tabs.setCurrentIndex(int(active_tab))

        stft = cfg.get("stft", {})
        self.results_stft_overlay_orders.setText(stft.get("overlay_orders", "1, 2, 3"))
        self.results_rpm_min.setText(stft.get("y_min", ""))
        self.results_rpm_max.setText(stft.get("y_max", ""))
        self.results_freq_min.setText(stft.get("freq_min", ""))
        self.results_freq_max.setText(stft.get("freq_max", ""))
        self.results_amp_min.setText(stft.get("amp_min", ""))
        self.results_amp_max.setText(stft.get("amp_max", ""))

        color_mode = stft.get("color_mode", "p99")
        idx = self.results_color_mode_combo.findData(color_mode)
        if idx >= 0:
            self.results_color_mode_combo.setCurrentIndex(idx)

        order_cut = cfg.get("order_cut", {})
        self.results_orders.setText(order_cut.get("orders", "1, 2, 3"))
        self.results_order_bandwidth.setText(order_cut.get("bandwidth", "0.25"))
        self.results_order_x_min.setText(order_cut.get("x_min", ""))
        self.results_order_x_max.setText(order_cut.get("x_max", ""))
        self.results_order_y_min.setText(order_cut.get("y_min", ""))
        self.results_order_y_max.setText(order_cut.get("y_max", ""))

        rms_band = cfg.get("rms_band", {})
        self.results_rms_bands.setText(rms_band.get("bands", "0-1000, 0-2500, 0-6400"))


    def _save_results_config_to_state(self) -> None:
        self.state.results_config = self._collect_results_config_from_ui()


    def _refresh_compare_tab(self) -> None:
        if not hasattr(self, "compare_reference_dataset_combo"):
            return

        self.compare_reference_dataset_combo.blockSignals(True)
        self.compare_reference_dataset_combo.clear()
        self.compare_dataset_list.clear()

        for dataset in self.state.datasets:
            self.compare_reference_dataset_combo.addItem(dataset["name"], dataset["id"])

            item = QListWidgetItem(dataset["name"])
            item.setData(Qt.UserRole, dataset["id"])
            self.compare_dataset_list.addItem(item)

        self.compare_reference_dataset_combo.blockSignals(False)


    def _get_compare_datasets_from_ui(self) -> list[dict]:
        ref_id = self.compare_reference_dataset_combo.currentData()

        if ref_id is None:
            raise ValueError("No reference dataset selected.")

        selected_ids = []
        for item in self.compare_dataset_list.selectedItems():
            selected_ids.append(item.data(Qt.UserRole))

        dataset_by_id = {ds["id"]: ds for ds in self.state.datasets}

        if ref_id not in dataset_by_id:
            raise ValueError("Reference dataset not found.")

        datasets = [dataset_by_id[ref_id]]

        for dataset_id in selected_ids:
            if dataset_id != ref_id and dataset_id in dataset_by_id:
                datasets.append(dataset_by_id[dataset_id])

        if len(datasets) < 2:
            raise ValueError("Select at least one dataset to compare with the reference.")

        return datasets

    def _run_advanced_compare(self) -> None:
        try:
            analysis_type = self.compare_analysis_type_combo.currentText()
            match_mode = self.compare_match_mode_combo.currentData()

            channel_type = self.results_channel_type_combo.currentText()
            y_axis_mode = self.results_y_axis_combo.currentData()

            if match_mode == "manual":
                pairs = self._get_manual_compare_pairs()

                if analysis_type == "STFT":
                    limits = self._read_results_limits()
                    outs = []

                    for pair in pairs:
                        out = run_stft_for_channel(
                            dataset=pair["dataset"],
                            dataset_cfg=self.state.analysis_config[pair["dataset"]["id"]],
                            channel_type=channel_type,
                            channel_index=pair["channel_index"],
                            y_axis_mode=y_axis_mode,
                        )
                        out["dataset_name"] = pair["dataset"]["name"]
                        outs.append(out)

                    self._active_stft_overlay_orders_text = self.compare_stft_overlay_orders.text()
                    self._plot_compare_stft_results(outs, limits)
                    self._active_stft_overlay_orders_text = None

                elif analysis_type == "Order Cut":
                    limits = self._read_order_cut_limits()
                    orders = parse_orders(self.compare_orders.text())
                    bandwidth_order = float(self.compare_order_bandwidth.text().strip())

                    outs = []

                    for pair in pairs:
                        out = run_order_cuts_for_channel(
                            dataset=pair["dataset"],
                            dataset_cfg=self.state.analysis_config[pair["dataset"]["id"]],
                            channel_type=channel_type,
                            channel_index=pair["channel_index"],
                            orders=orders,
                            bandwidth_order=bandwidth_order,
                        )
                        out["dataset_name"] = pair["dataset"]["name"]
                        outs.append(out)

                    self._plot_compare_order_cut_results(outs, y_axis_mode, limits)

                elif analysis_type == "RMS Band":
                    limits = self._read_order_cut_limits()
                    bands = parse_rms_bands(self.compare_rms_bands.text())

                    outs = []

                    for pair in pairs:
                        out = run_rms_bands_for_channel(
                            dataset=pair["dataset"],
                            dataset_cfg=self.state.analysis_config[pair["dataset"]["id"]],
                            channel_type=channel_type,
                            channel_index=pair["channel_index"],
                            bands=bands,
                        )
                        out["dataset_name"] = pair["dataset"]["name"]
                        outs.append(out)

                    self._plot_compare_rms_band_results(outs, y_axis_mode, limits)

            else:
                datasets = self._get_compare_datasets_from_ui()
                selected = self.results_channel_combo.currentData()

                if selected is None or selected == "all":
                    QMessageBox.warning(
                        self,
                        "Advanced Compare",
                        "Select one reference channel, not ALL."
                    )
                    return

                if analysis_type == "STFT":
                    limits = self._read_results_limits()

                    outs = run_compare_stft(
                        datasets=datasets,
                        analysis_config=self.state.analysis_config,
                        channel_type=channel_type,
                        reference_channel_index=int(selected),
                        y_axis_mode=y_axis_mode,
                    )

                    self._active_stft_overlay_orders_text = self.compare_stft_overlay_orders.text()
                    self._plot_compare_stft_results(outs, limits)
                    self._active_stft_overlay_orders_text = None

                elif analysis_type == "Order Cut":
                    limits = self._read_order_cut_limits()
                    orders = parse_orders(self.compare_orders.text())
                    bandwidth_order = float(self.compare_order_bandwidth.text().strip())

                    outs = run_compare_order_cut(
                        datasets=datasets,
                        analysis_config=self.state.analysis_config,
                        channel_type=channel_type,
                        reference_channel_index=int(selected),
                        orders=orders,
                        bandwidth_order=bandwidth_order,
                    )

                    self._plot_compare_order_cut_results(outs, y_axis_mode, limits)

                elif analysis_type == "RMS Band":
                    limits = self._read_order_cut_limits()
                    bands = parse_rms_bands(self.compare_rms_bands.text())

                    outs = run_compare_rms_bands(
                        datasets=datasets,
                        analysis_config=self.state.analysis_config,
                        channel_type=channel_type,
                        reference_channel_index=int(selected),
                        bands=bands,
                    )

                    self._plot_compare_rms_band_results(outs, y_axis_mode, limits)

        except Exception as exc:
            QMessageBox.critical(self, "Advanced Compare error", str(exc))
            return  

    def _populate_compare_manual_table(self) -> None:
        self.compare_manual_table.setRowCount(0)

        try:
            datasets = self._get_compare_datasets_from_ui()
        except Exception as exc:
            QMessageBox.warning(self, "Manual match", str(exc))
            return

        channel_type = self.results_channel_type_combo.currentText()

        for row, ds in enumerate(datasets):
            cfg = self.state.analysis_config.get(ds["id"])
            if cfg is None:
                continue

            try:
                channels = get_available_stft_channels(
                    dataset=ds,
                    dataset_cfg=cfg,
                    channel_type=channel_type,
                )
            except Exception:
                channels = []

            self.compare_manual_table.insertRow(row)

            dataset_item = QTableWidgetItem(ds["name"])
            dataset_item.setFlags(dataset_item.flags() & ~Qt.ItemIsEditable)
            self.compare_manual_table.setItem(row, 0, dataset_item)

            channel_combo = QComboBox()
            for idx, ch in enumerate(channels):
                label = (
                    f"{idx} | {ch['signal_key']} | {ch['name']} | "
                    f"group={ch.get('group') or '-'} | axis={ch.get('axis') or '-'}"
                )
                channel_combo.addItem(label, idx)

            self.compare_manual_table.setCellWidget(row, 1, channel_combo)

            id_item = QTableWidgetItem(ds["id"])
            id_item.setFlags(id_item.flags() & ~Qt.ItemIsEditable)
            self.compare_manual_table.setItem(row, 2, id_item)

    def _get_manual_compare_pairs(self) -> list[dict]:
        pairs = []

        for row in range(self.compare_manual_table.rowCount()):
            dataset_id_item = self.compare_manual_table.item(row, 2)
            channel_combo = self.compare_manual_table.cellWidget(row, 1)

            if dataset_id_item is None or channel_combo is None:
                continue

            dataset_id = dataset_id_item.text()
            channel_index = channel_combo.currentData()

            ds = None
            for dataset in self.state.datasets:
                if dataset["id"] == dataset_id:
                    ds = dataset
                    break

            if ds is None:
                continue

            pairs.append(
                {
                    "dataset": ds,
                    "channel_index": int(channel_index),
                }
            )

        if len(pairs) < 2:
            raise ValueError("Manual compare requires at least two dataset/channel pairs.")

        return pairs
    

    def _on_results_processing_tab_changed(self, index: int) -> None:
        tab_text = self.results_processing_tabs.tabText(index)

        if tab_text in {"Compare", "Matrix"}:
            self.results_processing_tabs.setMaximumHeight(360)
        else:
            self.results_processing_tabs.setMaximumHeight(170)


    def _on_figure_preset_changed(self, index: int) -> None:
        preset = self.results_fig_preset_combo.currentData()

        if preset is None:
            self.results_fig_width.setEnabled(True)
            self.results_fig_height.setEnabled(True)
            return

        width, height = preset

        self.results_fig_width.setText(f"{width:g}")
        self.results_fig_height.setText(f"{height:g}")

        self.results_fig_width.setEnabled(False)
        self.results_fig_height.setEnabled(False)



    def _populate_compare_matrix_table(self) -> None:
        self.compare_matrix_table.setRowCount(0)

        try:
            datasets = self._get_compare_datasets_from_ui()
        except Exception as exc:
            QMessageBox.warning(self, "STFT matrix", str(exc))
            return

        channel_type = self.results_channel_type_combo.currentText()

        for row, ds in enumerate(datasets):
            cfg = self.state.analysis_config.get(ds["id"])
            if cfg is None:
                continue

            try:
                channels = get_available_stft_channels(
                    dataset=ds,
                    dataset_cfg=cfg,
                    channel_type=channel_type,
                )
            except Exception:
                channels = []

            self.compare_matrix_table.insertRow(row)

            dataset_item = QTableWidgetItem(ds["name"])
            dataset_item.setFlags(dataset_item.flags() & ~Qt.ItemIsEditable)
            self.compare_matrix_table.setItem(row, 0, dataset_item)

            channel_list = QListWidget()
            channel_list.setSelectionMode(QAbstractItemView.MultiSelection)

            for idx, ch in enumerate(channels):
                label = (
                    f"{idx} | {ch['signal_key']} | {ch['name']} | "
                    f"group={ch.get('group') or '-'} | axis={ch.get('axis') or '-'}"
                )
                item = QListWidgetItem(label)
                item.setData(Qt.UserRole, idx)
                channel_list.addItem(item)

            self.compare_matrix_table.setCellWidget(row, 1, channel_list)

            id_item = QTableWidgetItem(ds["id"])
            id_item.setFlags(id_item.flags() & ~Qt.ItemIsEditable)
            self.compare_matrix_table.setItem(row, 2, id_item)

        self.compare_matrix_table.resizeRowsToContents()


    def _get_matrix_compare_pairs(self) -> list[dict]:
        pairs = []

        for row in range(self.compare_matrix_table.rowCount()):
            dataset_id_item = self.compare_matrix_table.item(row, 2)
            channel_list = self.compare_matrix_table.cellWidget(row, 1)

            if dataset_id_item is None or channel_list is None:
                continue

            dataset_id = dataset_id_item.text()

            ds = None
            for dataset in self.state.datasets:
                if dataset["id"] == dataset_id:
                    ds = dataset
                    break

            if ds is None:
                continue

            selected_channels = []
            for item in channel_list.selectedItems():
                selected_channels.append(int(item.data(Qt.UserRole)))

            for ch_idx in selected_channels:
                pairs.append(
                    {
                        "dataset": ds,
                        "channel_index": ch_idx,
                        "row": row,
                    }
                )

        if not pairs:
            raise ValueError("Select at least one channel in the STFT matrix table.")

        return pairs
    
    def _run_matrix_compare_stft(self) -> None:
        try:
            pairs = self._get_matrix_compare_pairs()

            channel_type = self.results_channel_type_combo.currentText()
            y_axis_mode = self.results_y_axis_combo.currentData()
            limits = self._read_matrix_limits()

            outs = []

            for pair in pairs:
                ds = pair["dataset"]

                cfg = self.state.analysis_config.get(ds["id"])
                if cfg is None:
                    continue

                out = run_stft_for_channel(
                    dataset=ds,
                    dataset_cfg=cfg,
                    channel_type=channel_type,
                    channel_index=pair["channel_index"],
                    y_axis_mode=y_axis_mode,
                )

                out["dataset_name"] = ds["name"]
                out["matrix_row"] = pair["row"]
                outs.append(out)

            if not outs:
                QMessageBox.warning(self, "STFT matrix", "No STFT results generated.")
                return

        except Exception as exc:
            QMessageBox.critical(self, "STFT matrix error", str(exc))
            return

        self._plot_stft_matrix_results(outs, limits)

    def _plot_stft_matrix_results(self, outs: list[dict], limits: dict) -> None:
        if not outs:
            QMessageBox.warning(self, "STFT matrix", "No results to plot")
            return

        self.results_figure.clear()

        dataset_names = []
        channel_labels = []

        for out in outs:
            ds_name = out.get("dataset_name", "dataset")
            ch = out["channel_info"]
            ch_label = f"{ch.get('group') or ch['signal_key']} {ch.get('axis') or ''}".strip()

            if ds_name not in dataset_names:
                dataset_names.append(ds_name)

            if ch_label not in channel_labels:
                channel_labels.append(ch_label)

        nrows = len(dataset_names)
        ncols = len(channel_labels)

        color_mode = limits.get("color_mode", "full")

        if color_mode == "manual":
            global_vmin = limits["amp_min"]
            global_vmax = limits["amp_max"]
        elif color_mode == "p99":
            all_values = np.concatenate([out["S"].ravel() for out in outs])
            global_vmin = np.nanpercentile(all_values, 1)
            global_vmax = np.nanpercentile(all_values, 99)
        else:
            all_values = np.concatenate([out["S"].ravel() for out in outs])
            global_vmin = np.nanmin(all_values)
            global_vmax = np.nanmax(all_values)

        try:
            overlay_text = getattr(
                self,
                "_active_stft_overlay_orders_text",
                None,
            ) or self.compare_stft_overlay_orders.text()
            overlay_orders = parse_orders(overlay_text)
        except Exception:
            overlay_orders = []

        n_orders = max(len(overlay_orders), 1)
        gray_levels = np.linspace(0.1, 0.8, n_orders)
        order_colors = [(g, g, g) for g in gray_levels]

        for out in outs:
            ds_name = out.get("dataset_name", "dataset")
            ch = out["channel_info"]
            ch_label = f"{ch.get('group') or ch['signal_key']} {ch.get('axis') or ''}".strip()

            row = dataset_names.index(ds_name)
            col = channel_labels.index(ch_label)

            ax = self.results_figure.add_subplot(nrows, ncols, row * ncols + col + 1)

            f = out["f"]
            y_axis = out["y_axis"]
            S = out["S"]

            mesh = ax.pcolormesh(
                f,
                y_axis,
                S,
                shading="auto",
                cmap="jet",
                vmin=global_vmin,
                vmax=global_vmax,
            )

            if row == 0:
                ax.set_title(ch_label)

            if col == 0:
                ax.set_ylabel(f"{ds_name}\n{out.get('y_axis_label', 'Y')}")
            else:
                ax.set_ylabel("")

            if row == nrows - 1:
                ax.set_xlabel("Frequency [Hz]")
            else:
                ax.set_xlabel("")

            if limits["freq_min"] is not None or limits["freq_max"] is not None:
                ax.set_xlim(
                    left=limits["freq_min"] if limits["freq_min"] is not None else np.nanmin(f),
                    right=limits["freq_max"] if limits["freq_max"] is not None else np.nanmax(f),
                )

            if limits["rpm_min"] is not None or limits["rpm_max"] is not None:
                ax.set_ylim(
                    bottom=limits["rpm_min"] if limits["rpm_min"] is not None else np.nanmin(y_axis),
                    top=limits["rpm_max"] if limits["rpm_max"] is not None else np.nanmax(y_axis),
                )

            if overlay_orders:
                if out.get("y_axis_mode") == "rpm":
                    rpm_for_overlay = y_axis

                    for i_order, order in enumerate(overlay_orders):
                        freq_line = order * rpm_for_overlay / 60.0
                        ax.plot(
                            freq_line,
                            rpm_for_overlay,
                            linestyle="--",
                            linewidth=1.1,
                            color=order_colors[i_order % len(order_colors)],
                            label=f"{order:g}X",
                        )

                elif out.get("y_axis_mode") == "time":
                    rpm_for_overlay = out.get("rpm_stft")
                    t_for_overlay = out.get("t_stft")

                    if rpm_for_overlay is not None and t_for_overlay is not None:
                        for i_order, order in enumerate(overlay_orders):
                            freq_line = order * rpm_for_overlay / 60.0
                            ax.plot(
                                freq_line,
                                t_for_overlay,
                                linestyle="--",
                                linewidth=1.1,
                                color=order_colors[i_order % len(order_colors)],
                                label=f"{order:g}X",
                            )

        cbar = self.results_figure.colorbar(
            mesh,
            ax=self.results_figure.axes,
            shrink=0.85,
        )
        cbar.set_label(outs[0].get("amplitude_label", "Amplitude"))

        self.results_figure.suptitle("STFT matrix compare")
        self.results_figure.tight_layout()
        self.results_canvas.draw()

        self.results_info.setPlainText(
            "\n".join([
                "STFT matrix compare completed",
                f"Datasets: {len(dataset_names)}",
                f"Channels: {len(channel_labels)}",
                f"Plots: {len(outs)}",
            ])
        )

        self.statusBar().showMessage("STFT matrix compare completed")

        self.state.last_results = {
            "type": "stft_matrix_compare",
            "data": outs,
        }


        def _read_matrix_limits(self):

            def read_float(widget):
                txt = widget.text().strip()

                if txt == "":
                    return None

                return float(txt)

            return {

                "rpm_min": read_float(self.matrix_rpm_min),
                "rpm_max": read_float(self.matrix_rpm_max),

                "freq_min": read_float(self.matrix_freq_min),
                "freq_max": read_float(self.matrix_freq_max),

                "amp_min": read_float(self.matrix_amp_min),
                "amp_max": read_float(self.matrix_amp_max),

                "color_mode": self.matrix_color_mode.currentData(),
            }