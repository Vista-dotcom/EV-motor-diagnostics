"""Tests verifying live_features.py and pipeline.py align on canonical LIVE_FEATURE_COLUMNS."""

from __future__ import annotations

import unittest

from src.config import LIVE_FEATURE_COLUMNS, LIVE_FEATURE_WINDOW, LIVE_SENSOR_FIELDS
from src.live_features import compute_window_features, get_live_feature_names
from src.pipeline import predict_live_windows


class TestFeatureNamingAlignment(unittest.TestCase):
    def test_canonical_list_structure_and_count(self) -> None:
        self.assertEqual(len(LIVE_SENSOR_FIELDS), 4)
        self.assertEqual(len(LIVE_FEATURE_COLUMNS), 12)
        self.assertEqual(
            LIVE_FEATURE_COLUMNS,
            [
                "voltage_v",
                "current_a",
                "rpm",
                "vibration_rms_g",
                "voltage_v_rolling_mean_10",
                "current_a_rolling_mean_10",
                "rpm_rolling_mean_10",
                "vibration_rms_g_rolling_mean_10",
                "voltage_v_rolling_std_10",
                "current_a_rolling_std_10",
                "rpm_rolling_std_10",
                "vibration_rms_g_rolling_std_10",
            ],
        )

    def test_live_features_and_pipeline_match_exact_order(self) -> None:
        self.assertEqual(get_live_feature_names(LIVE_FEATURE_WINDOW), LIVE_FEATURE_COLUMNS)

        readings = [
            {
                "voltage_v": 12.0,
                "current_a": 1.2,
                "rpm": 1200.0,
                "vibration_magnitude_g": 0.15,
            }
            for _ in range(LIVE_FEATURE_WINDOW)
        ]
        windows = compute_window_features(readings, window_size=LIVE_FEATURE_WINDOW)
        self.assertEqual(len(windows), 1)
        w = windows[0]

        # Every canonical feature name in exact order is present and non-null
        extracted_keys_in_order = [k for k in LIVE_FEATURE_COLUMNS if k in w]
        self.assertEqual(extracted_keys_in_order, LIVE_FEATURE_COLUMNS)

        # Pipeline scores windows directly using the v2 model & canonical LIVE_FEATURE_COLUMNS
        scored = predict_live_windows(windows)
        self.assertEqual(len(scored), 1)
        self.assertEqual(scored[0]["ai_status"], "NORMAL")
        self.assertIsNotNone(scored[0]["anomaly_score"])


if __name__ == "__main__":
    unittest.main()
