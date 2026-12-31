import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import savemat

from app.gui.state import AppState
from app.workflows.analysis_input_builder import build_analysis_inputs
from app.workflows.import_workflow import import_measurement
from app.workflows.mat_import import (
    apply_mat_config,
    is_pulse_channel,
    needs_mat_configuration,
    suggested_role,
)
from app.workflows.project_io import load_project, save_project


class MatImportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.mat = Path(tmp.name) / "measurement.mat"
        self.project = Path(tmp.name) / "project.json"

    def test_complete_signals_keep_their_own_clocks_and_need_no_dialog(self):
        savemat(self.mat, {
            "Signal_00": dict(name="Acc", signal=np.arange(100), fs=100, unit="m/s^2"),
            "Signal_01": dict(name="Speed", signal=np.arange(10), time=np.arange(10) / 10, unit="rpm"),
            "Obj": dict(extra=np.arange(100)),
        })
        raw = import_measurement(self.mat)
        self.assertFalse(needs_mat_configuration(raw))
        self.assertEqual(raw.signal_keys(), ["Signal_00", "Signal_01"])
        self.assertEqual(raw.metadata["mat_layout"], "Signal_*")
        # A previous project may have supplied values now present in the file.
        apply_mat_config(raw, {"original_fs": 1, "units": {"Signal_00": "g"}})
        self.assertEqual(raw.signals["Signal_00"].fs, 100)
        self.assertEqual(raw.signals["Signal_00"].unit, "m/s^2")
        np.testing.assert_array_equal(raw.signals["Signal_01"].time, np.arange(10) / 10)

    def test_missing_units_allow_different_native_rates(self):
        savemat(self.mat, {
            "Signal_00": dict(name="Gear X 4/4", signal=np.arange(50), fs=50000, unit=""),
            "Signal_07": dict(name="Speed_CNT 2/2", signal=np.arange(20), fs=20000),
        })
        raw = import_measurement(self.mat)
        self.assertTrue(needs_mat_configuration(raw))
        self.assertEqual([suggested_role(s) for s in raw.signals.values()], ["acc", "tacho"])
        apply_mat_config(raw, {"units": {"Signal_07": "rpm"}})
        self.assertIsNone(raw.signals["Signal_00"].unit)
        self.assertEqual(raw.signals["Signal_07"].unit, "rpm")
        self.assertEqual([s.fs for s in raw.signals.values()], [50000, 20000])

    def test_obj_requires_a_real_acquisition_rate(self):
        savemat(self.mat, {"Obj": dict(trigger=np.arange(20), note="run", scale=2)})
        raw = import_measurement(self.mat)
        self.assertTrue(needs_mat_configuration(raw))
        self.assertEqual(raw.signal_keys(), ["trigger"])
        for rate in (None, "", 0, -1, "nan", "inf", "unknown"):
            with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, "original sampling"):
                apply_mat_config(raw, {"original_fs": rate})
        self.assertIsNone(raw.signals["trigger"].time)
        self.assertIsNone(raw.signals["trigger"].fs)

    def test_obj_project_round_trip_preserves_mapping_units_and_ttl_alignment(self):
        n = np.arange(1024)
        fields = {
            "trigger": 3.3 * (n % 64 == 1),
            "Acc_Stage_1": np.sin(n).reshape(-1, 1),
            "Acc_Stage_2": np.cos(n),
            "mic": n / 1024,
            "Toruqe_HF": 0.1 * n,
        }
        savemat(self.mat, {"Obj": fields})
        raw = import_measurement(self.mat)
        self.assertEqual(raw.metadata["mat_layout"], "Obj")
        self.assertEqual(raw.signal_keys(), list(fields))
        self.assertTrue(is_pulse_channel(raw.signals["trigger"]))
        roles = {key: suggested_role(sig) for key, sig in raw.signals.items()}
        self.assertEqual(list(roles.values()), ["tacho", "acc", "acc", "mic", "other"])
        roles["Acc_Stage_2"] = ""  # User chose to exclude this channel.
        options = {"original_fs": 1024, "units": {"trigger": "V", "mic": "Pa"}}
        apply_mat_config(raw, options)
        dataset = {
            "id": "run", "name": "Run", "raw": raw, "import_config": options,
            "assignments": {key: {"role": role} for key, role in roles.items()},
        }
        analysis = {
            "time_window": {"start_s": 0.0, "end_s": 1.0},
            "processing": {"target_fs": 512},
            "speed_source": {
                "signal_key": "trigger", "mode": "ttl_pulse", "pulses_per_rev": 2, "ttl_threshold": 2.5,
            },
        }
        state = AppState(datasets=[dataset], current_dataset_id="run", analysis_config={"run": analysis})
        save_project(state, self.project)
        restored = load_project(self.project)
        ds = restored.datasets[0]
        self.assertEqual(ds["assignments"], dataset["assignments"])
        self.assertEqual(ds["import_config"], options)
        sigs = ds["raw"].signals
        self.assertEqual(sigs["mic"].unit, "Pa")
        self.assertIsNone(sigs["Acc_Stage_1"].unit)
        for key, sig in sigs.items():
            np.testing.assert_array_equal(sig.samples, fields[key].squeeze())
            np.testing.assert_array_equal(sig.time, n / 1024)
            self.assertEqual(sig.fs, 1024)
        inputs = build_analysis_inputs(ds, restored.analysis_config["run"])
        self.assertEqual(len(inputs["acc"]), 1)
        self.assertEqual(len(inputs["time_uniform"]), 512)
        np.testing.assert_allclose(inputs["speed"]["samples_uniform"], 480)
        for ch in [inputs["acc"][0], inputs["mic"][0], inputs["speed"]]:
            np.testing.assert_array_equal(ch["time_uniform"], np.arange(512) / 512)

    def test_old_project_without_import_settings_loads_as_before(self):
        savemat(self.mat, {"Signal_01": dict(signal=np.arange(20), fs=1000)})
        self.project.write_text(json.dumps({
            "version": 1,
            "datasets": [{"id": "a", "source_path": str(self.mat), "name": "Legacy"}],
        }), encoding="utf-8")
        ds = load_project(self.project).datasets[0]
        self.assertEqual(ds["raw"].signals["Signal_01"].fs, 1000)
        self.assertEqual(ds["assignments"], {})

    def test_obj_without_channel_vectors_is_rejected(self):
        savemat(self.mat, {"Obj": dict(note="run", factor=2, matrix=np.ones((3, 4)))})
        with self.assertRaisesRegex(ValueError, "Obj"):
            import_measurement(self.mat)
