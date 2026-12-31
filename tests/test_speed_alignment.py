import unittest
from pathlib import Path

import numpy as np

from app.core.models.signals import MeasurementFile, SignalData
from app.workflows.analysis_input_builder import build_analysis_inputs, build_speed_inputs
from app.workflows.speed_extraction import speed_extraction_v1


class SpeedAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.fs = 51200
        self.index = np.arange(3 * self.fs)
        self.time = 5.0 + self.index / self.fs
        self.signals = {
            "acc": SignalData("Motor", np.sin(2 * np.pi * 100 * self.time), self.time, self.fs),
        }
        self.dataset = {
            "id": "run",
            "name": "Run",
            "raw": MeasurementFile(Path("run.mat"), "mat", self.signals),
            "assignments": {"speed": {"role": "tacho"}, "acc": {"role": "acc"}},
        }
        self.config = {
            "processing": {"target_fs": 25600},
            "time_window": {"start_s": 5.1, "end_s": 7.9},
            "speed_source": {"signal_key": "speed"},
        }

    def test_ttl_edges_are_converted_before_changing_sample_rate(self):
        # One-sample pulses between target samples, two pulses per revolution.
        period = np.where(self.time < 6.5, 1280, 640)
        ttl = 5.0 * (self.index % period == 1)
        self.signals["speed"] = SignalData("TTL", ttl, self.time, self.fs)
        for edge in ("rising", "falling"):
            with self.subTest(edge=edge):
                self.config["speed_source"].update(
                    mode="ttl_pulse", pulses_per_rev=2, ttl_threshold=2.5, edge=edge,
                )
                inputs = build_analysis_inputs(self.dataset, self.config)
                acc = inputs["acc"][0]
                speed = inputs["speed"]
                self.assertEqual(speed["fs"], acc["fs"])
                self.assertEqual(speed["fs"], 25600)
                np.testing.assert_array_equal(speed["time_uniform"], acc["time_uniform"])
                self.assertEqual(len(speed["samples_uniform"]), len(acc["samples_uniform"]))
                t = inputs["time_uniform"]
                np.testing.assert_allclose(speed["samples_uniform"][t < 6.4], 1200)
                np.testing.assert_allclose(speed["samples_uniform"][t > 6.6], 2400)

    def test_can_uses_actual_timestamps_and_neighbours_outside_the_window(self):
        self.config["speed_source"]["mode"] = "rpm_can"
        self.config["time_window"] = {"start_s": 5.1001, "end_s": 7.9005}
        for fs in (500, 1000):
            with self.subTest(fs=fs):
                times = 5.0 + np.arange(3 * fs) / fs
                times[1::2] += 0.00015
                rpm = 900 + 400 * (times - 5)
                self.signals["speed"] = SignalData("CAN", rpm, times, fs)
                inputs = build_analysis_inputs(self.dataset, self.config)
                expected = 900 + 400 * (inputs["acc"][0]["time_uniform"] - 5)
                np.testing.assert_allclose(inputs["speed"]["samples_uniform"], expected)

    def test_sparse_can_column_and_override_keep_time_origin(self):
        times = 5.0 + np.arange(30000) / 10000
        rpm = np.full_like(times, np.nan)
        rpm[::20] = 1000 * (times[::20] - 5)
        self.signals["speed"] = SignalData("CAN", rpm, time=times)
        self.config["time_window"] = {"start_s": 5.0, "end_s": 8.0}
        for override in (None, 500):
            with self.subTest(override=override):
                self.config["speed_source"].update(mode="rpm_can", fs_override=override)
                speed = build_speed_inputs(self.dataset, self.config)
                self.assertAlmostEqual(speed["fs_original"], 500)
                self.assertAlmostEqual(speed["samples_uniform"][25600], 1000)
                self.assertAlmostEqual(speed["samples_uniform"][-1], 2998)

    def test_direct_rpm_uses_original_samples_on_a_matching_grid(self):
        self.config["processing"]["target_fs"] = self.fs
        self.config["time_window"] = {"start_s": 5.0, "end_s": 8.0}
        rpm = 1500 + 300 * np.sin(self.time)
        self.signals["speed"] = SignalData("RPM", rpm, self.time, self.fs)
        inputs = build_analysis_inputs(self.dataset, self.config)
        np.testing.assert_array_equal(inputs["speed"]["samples_uniform"], rpm)

    def test_direct_rpm_can_start_one_fraction_of_a_sample_after_the_accelerometer(self):
        t = 20e-6 + np.arange(2000) / 20000
        self.signals["acc"] = SignalData("Motor", np.zeros(5000), fs=50000)
        self.signals["speed"] = SignalData("Speed_CNT", 900 + 1000 * t, time=t, fs=20000)
        self.config["time_window"] = {"start_s": 0, "end_s": 0.1}
        self.config["processing"]["target_fs"] = 50000
        inputs = build_analysis_inputs(self.dataset, self.config)
        speed = inputs["speed"]
        np.testing.assert_array_equal(speed["time_uniform"], inputs["acc"][0]["time_uniform"])
        np.testing.assert_array_equal(speed["source"]["time"], t)
        self.assertAlmostEqual(speed["samples_uniform"][0], 900.02)
        self.assertAlmostEqual(speed["samples_uniform"][1000], 920)
        self.signals["speed"].time = t + 0.001
        with self.assertRaisesRegex(ValueError, "speed signal range"):
            build_speed_inputs(self.dataset, self.config)

    def test_can_frames_rounded_to_accelerometer_samples_cover_the_full_window(self):
        times = np.arange(25600) / 25600
        indices = np.rint(np.arange(1000) * 25.6).astype(int)
        rpm = np.full_like(times, np.nan)
        rpm[indices] = 1000 + np.arange(1000)
        self.signals["speed"] = SignalData("CAN", rpm, time=times)
        self.config["time_window"] = {"start_s": 0.0, "end_s": 1.0}
        self.config["speed_source"]["mode"] = "rpm_can"
        speed = build_speed_inputs(self.dataset, self.config)
        np.testing.assert_array_equal(speed["samples_uniform"][indices], rpm[indices])
        self.assertEqual(speed["samples_uniform"][-1], 1999)

    def test_smoothing_short_ttl_traces_preserves_constant_speed(self):
        ttl = (np.arange(100) % 20 == 1).astype(float)
        rpm, times = speed_extraction_v1(ttl, 1000, 0.5, 1, smooth_window=9)
        self.assertEqual(len(rpm), len(times))
        np.testing.assert_allclose(rpm, 3000)

    def test_disjoint_window_is_rejected_instead_of_extending_one_rpm(self):
        self.signals["speed"] = SignalData("RPM", np.full(500, 800), fs=500)
        with self.assertRaisesRegex(ValueError, "speed signal range"):
            build_speed_inputs(self.dataset, self.config)
