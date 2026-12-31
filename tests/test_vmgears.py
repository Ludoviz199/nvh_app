import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from app.gui.state import AppState
from app.workflows.analysis_input_builder import build_analysis_inputs
from app.workflows.analysis_prep import suggested_trigger_window
from app.workflows.import_workflow import import_measurement, initial_assignments
from app.workflows.project_io import load_project, save_project


class VMGearsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "run.TXT"
        # XML order deliberately differs from the acquisition channel numbers.
        self.header = """<VMG Text File Header Begin>\r
<?xml version="1.0" encoding="UTF-8"?>
<header>
  <data_header sampling_frequency="1000" rows_number="100">
    <sensor_mapping>
      <item channel="3" name="Mic" sensor_type="vibration" vibration_type="microphone_icp" sensitivity="45"/>
      <item channel="1" name="Acc A" sensor_type="vibration" vibration_type="none" sensitivity="1"/>
      <item channel="0" name="Shaft" sensor_type="trigger_drive" trigger_type="inductive" trigger_pulses_per_revolution="2"/>
      <item channel="2" name="Acc B" sensor_type="vibration" vibration_type="none" sensitivity="10"/>
    </sensor_mapping>
  </data_header>
</header>
<VMG Text File Header End>\r
"""
        n = np.arange(100)
        self.data = np.column_stack((4 * (n % 10 == 3), n - 42, -n, (n + 1) / 100))

    def load(self, header=None, data=None):
        with self.path.open("wb") as stream:
            stream.write((self.header if header is None else header).encode("utf-8-sig"))
            np.savetxt(stream, self.data if data is None else data, fmt="%.9g", delimiter="\t")
        return import_measurement(self.path)

    def test_channel_order_timing_and_physical_samples(self):
        raw = self.load()
        self.assertEqual(raw.format_name, "vmgears")
        self.assertEqual([s.name for s in raw.signals.values()], ["Shaft", "Acc A", "Acc B", "Mic"])
        self.assertEqual([s.unit for s in raw.signals.values()], [None, "m/s^2", "m/s^2", "Pa"])
        self.assertEqual([a["role"] for a in initial_assignments(raw).values()], ["tacho", "acc", "acc", "mic"])
        for col, signal in enumerate(raw.signals.values()):
            np.testing.assert_array_equal(signal.samples, self.data[:, col])
            np.testing.assert_array_equal(signal.time, np.arange(100) / 1000)
            self.assertEqual(signal.fs, 1000)
        mic = raw.signals["Signal_03"]
        self.assertEqual(mic.metadata["sensitivity"], "45")
        self.assertEqual(mic.metadata["sensitivity_unit"], "mV/Pa")
        self.assertEqual(raw.signals["Signal_02"].metadata["sensitivity_unit"], "mV/(m/s^2)")

    def test_measured_window_and_pulses_per_revolution_survive_project_reload(self):
        raw = self.load()
        trigger = raw.signals["Signal_00"]
        self.assertEqual(trigger.metadata["pulses_per_rev"], 2)
        self.assertEqual(trigger.metadata["trigger_type"], "inductive")
        start, end = suggested_trigger_window(trigger, 2.5)
        self.assertEqual((start, end), (0.013, 0.093))
        config = {
            "time_window": {"start_s": start, "end_s": end},
            "processing": {"target_fs": 500},
            "speed_source": {
                "signal_key": "Signal_00", "mode": "ttl_pulse", "ttl_threshold": 2.5,
                "pulses_per_rev": trigger.metadata["pulses_per_rev"],
            },
        }
        mapping = initial_assignments(raw)
        mapping["Signal_02"]["role"] = ""
        ds = {"id": "run", "name": "VMG", "assignments": mapping, "raw": raw}
        project = self.path.with_suffix(".json")
        save_project(AppState(datasets=[ds], analysis_config={"run": config}), project)
        state = load_project(project)
        restored = state.datasets[0]
        self.assertEqual(restored["assignments"], mapping)
        self.assertEqual(restored["raw"].signals["Signal_03"].unit, "Pa")
        inputs = build_analysis_inputs(restored, state.analysis_config["run"])
        self.assertEqual(len(inputs["acc"]), 1)
        np.testing.assert_allclose(inputs["speed"]["samples_uniform"], 3000)
        for key in ("acc", "mic"):
            np.testing.assert_array_equal(inputs[key][0]["time_uniform"], inputs["speed"]["time_uniform"])

    def test_no_guessed_window_without_pulses_or_ppr(self):
        data = self.data.copy()
        data[:, 0] = 0
        self.assertIsNone(suggested_trigger_window(self.load(data=data).signals["Signal_00"], 2.5))
        raw = self.load(self.header.replace(' trigger_pulses_per_revolution="2"', ""))
        self.assertIsNone(suggested_trigger_window(raw.signals["Signal_00"], 2.5))

    def test_incomplete_or_inconsistent_vmgears_data_is_reported(self):
        for old, new in [
            ("<VMG Text File Header End>", ""),
            ("</sensor_mapping>", ""),
            ('channel="1"', 'channel="2"'),
            ('sampling_frequency="1000"', 'sampling_frequency="nan"'),
            ('rows_number="100"', 'rows_number="101"'),
            ('trigger_pulses_per_revolution="2"', 'trigger_pulses_per_revolution="0"'),
        ]:
            with self.subTest(field=old), self.assertRaisesRegex(ValueError, "VMGears"):
                self.load(self.header.replace(old, new))
        with self.assertRaisesRegex(ValueError, "columns"):
            self.load(data=self.data[:, :3])
        self.data[2, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.load()

    def test_plain_txt_and_dat_still_use_the_table_reader(self):
        for extension in (".txt", ".dat"):
            with self.subTest(extension=extension):
                path = self.path.with_suffix(extension)
                path.write_text("time\tA\tB\n0\t1\t2\n0.1\t3\t4\n", encoding="utf-8")
                raw = import_measurement(path)
                self.assertEqual(raw.format_name, "txt")
                self.assertEqual(raw.signal_keys(), ["A", "B"])
                self.assertEqual(initial_assignments(raw), {})
                np.testing.assert_array_equal(raw.signals["A"].time, [0.0, 0.1])
