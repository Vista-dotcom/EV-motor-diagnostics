"""Unit tests for src/live_features.py and Isolation Forest feature compatibility checks."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from src.live_features import (
    check_isolation_forest_feature_compatibility,
    compute_session_window_features,
    compute_window_features,
)
from src.live_store import init_db, insert_reading, query_readings, start_session


class TestLiveFeatures(unittest.TestCase):
    def test_all_valid_window_hand_computed(self) -> None:
        # 4 frames, window_size=3 -> 2 windows: [0,1,2] and [1,2,3]
        readings = [
            {
                "session_id": 1,
                "timestamp_utc": "2026-12-04T00:00:00+00:00",
                "timestamp_ms": 100,
                "voltage_v": 12.0,
                "current_a": 1.0,
                "power_w": 12.0,
                "rpm": 1000.0,
                "vibration_magnitude_g": 0.1,
            },
            {
                "session_id": 1,
                "timestamp_utc": "2026-12-04T00:00:01+00:00",
                "timestamp_ms": 200,
                "voltage_v": 12.0,
                "current_a": 2.0,
                "power_w": 24.0,
                "rpm": 1200.0,
                "vibration_magnitude_g": 0.2,
            },
            {
                "session_id": 1,
                "timestamp_utc": "2026-12-04T00:00:02+00:00",
                "timestamp_ms": 300,
                "voltage_v": 12.0,
                "current_a": 3.0,
                "power_w": 36.0,
                "rpm": 1400.0,
                "vibration_magnitude_g": 0.3,
            },
            {
                "session_id": 1,
                "timestamp_utc": "2026-12-04T00:00:03+00:00",
                "timestamp_ms": 400,
                "voltage_v": 13.0,
                "current_a": 3.0,
                "power_w": 39.0,
                "rpm": 1400.0,
                "vibration_magnitude_g": 0.3,
            },
        ]

        out = compute_window_features(readings, window_size=3)
        self.assertEqual(len(out), 2)

        w0 = out[0]
        self.assertTrue(w0["scored"])
        self.assertEqual(w0["state"], "ok")
        self.assertEqual(w0["frame_count_in_window"], 3)
        self.assertEqual(w0["null_counts"], {
            "voltage_v": 0,
            "current_a": 0,
            "power_w": 0,
            "rpm": 0,
            "vibration_magnitude_g": 0,
        })

        # Hand-computed RMS for [0.1, 0.2, 0.3] = sqrt((0.01 + 0.04 + 0.09)/3)
        expected_rms_0 = math.sqrt((0.01 + 0.04 + 0.09) / 3.0)
        self.assertAlmostEqual(w0["vibration_rms_g"], expected_rms_0, places=9)
        self.assertAlmostEqual(w0["voltage_v_rolling_mean_3"], 12.0, places=9)
        self.assertAlmostEqual(w0["voltage_v_rolling_std_3"], 0.0, places=9)
        self.assertAlmostEqual(w0["current_a_rolling_mean_3"], 2.0, places=9)
        # std([1, 2, 3], ddof=0) = sqrt(2/3)
        self.assertAlmostEqual(w0["current_a_rolling_std_3"], math.sqrt(2.0 / 3.0), places=9)
        self.assertAlmostEqual(w0["rpm_rolling_mean_3"], 1200.0, places=9)
        self.assertAlmostEqual(w0["power_w_rolling_mean_3"], 24.0, places=9)

    def test_window_over_50_percent_missing_is_skipped_not_imputed(self) -> None:
        # 4-frame window with 3 out of 4 rpm values None (75% > 50%)
        readings = [
            {"voltage_v": 12.0, "current_a": 1.0, "power_w": 12.0, "rpm": 1200.0, "vibration_magnitude_g": 0.1},
            {"voltage_v": 12.0, "current_a": 1.0, "power_w": 12.0, "rpm": None, "vibration_magnitude_g": 0.1},
            {"voltage_v": 12.0, "current_a": 1.0, "power_w": 12.0, "rpm": None, "vibration_magnitude_g": 0.1},
            {"voltage_v": 12.0, "current_a": 1.0, "power_w": 12.0, "rpm": None, "vibration_magnitude_g": 0.1},
        ]
        out = compute_window_features(readings, window_size=4, max_missing_fraction=0.5)
        self.assertEqual(len(out), 1)
        w = out[0]
        self.assertFalse(w["scored"])
        self.assertEqual(w["state"], "insufficient_sensors")
        self.assertEqual(w["null_counts"]["rpm"], 3)
        self.assertIsNone(w["vibration_rms_g"])
        self.assertIsNone(w["rpm_rolling_mean_4"])
        self.assertIsNone(w["voltage_v_rolling_mean_4"])

    def test_window_under_threshold_ignores_nulls_per_field(self) -> None:
        # 4-frame window: 1 of 4 rpm values is None (25% <= 50%), 1 of 4 vibration is None (25% <= 50%)
        readings = [
            {"voltage_v": 12.0, "current_a": 1.0, "power_w": 12.0, "rpm": 1000.0, "vibration_magnitude_g": 0.2},
            {"voltage_v": 12.0, "current_a": 1.0, "power_w": 12.0, "rpm": None, "vibration_magnitude_g": 0.4},
            {"voltage_v": 12.0, "current_a": 1.0, "power_w": 12.0, "rpm": 1200.0, "vibration_magnitude_g": None},
            {"voltage_v": 12.0, "current_a": 1.0, "power_w": 12.0, "rpm": 1400.0, "vibration_magnitude_g": 0.4},
        ]
        out = compute_window_features(readings, window_size=4, max_missing_fraction=0.5)
        self.assertEqual(len(out), 1)
        w = out[0]
        self.assertTrue(w["scored"])
        self.assertEqual(w["state"], "ok")
        self.assertEqual(w["null_counts"]["rpm"], 1)
        self.assertEqual(w["null_counts"]["vibration_magnitude_g"], 1)
        # RPM mean over [1000, 1200, 1400] = 1200 (null ignored, NOT treated as 0)
        self.assertAlmostEqual(w["rpm_rolling_mean_4"], 1200.0, places=9)
        # RMS over [0.2, 0.4, 0.4] = sqrt((0.04 + 0.16 + 0.16)/3)
        self.assertAlmostEqual(w["vibration_rms_g"], math.sqrt(0.36 / 3.0), places=9)

    def test_sqlite_round_trip_and_isolation_forest_compatibility_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "roundtrip.db"
            init_db(db_path)
            sid = start_session("motor-rt", path=db_path)
            for i in range(10):
                insert_reading(
                    sid,
                    {
                        "timestamp_ms": (i + 1) * 100,
                        "voltage_v": 12.0,
                        "current_a": 1.2,
                        "power_w": 14.4,
                        "rpm": 1200.0,
                        "vibration_magnitude_g": 0.15,
                        "state": "ok",
                    },
                    path=db_path,
                )

            raw_rows = query_readings(sid, path=db_path)
            self.assertEqual(len(raw_rows), 10)
            self.assertIn("vibration_magnitude_g", raw_rows[0])
            self.assertAlmostEqual(raw_rows[0]["vibration_magnitude_g"], 0.15)

            feats = compute_session_window_features(sid, window_size=10, db_path=db_path)
            self.assertEqual(len(feats), 1)
            self.assertTrue(feats[0]["scored"])
            self.assertAlmostEqual(feats[0]["vibration_rms_g"], 0.15, places=9)

            compat = check_isolation_forest_feature_compatibility(feats[0])
            # Confirm mismatches are explicitly surfaced (e.g., missing temperature_c)
            self.assertIn("temperature_c", compat["missing_for_isolation_forest"])
            self.assertIn("vibration_rms_g", compat["matched"])


if __name__ == "__main__":
    unittest.main()
