"""Tests for tail-frame passthrough, null handling, and model-feature isolation."""

from __future__ import annotations

import math
import unittest

from src.config import LIVE_FEATURE_COLUMNS
from src.live_features import compute_window_features, extract_model_features_df


class TestLiveFeaturesPassthrough(unittest.TestCase):
    def test_tail_frame_raw_values_passthrough(self) -> None:
        readings = [
            {
                "voltage_v": 12.0,
                "current_a": 1.1,
                "power_w": 13.2,
                "rpm": 1150.0,
                "vibration_magnitude_g": 0.10,
                "temperature_c": 42.0,
            }
            for _ in range(9)
        ] + [
            {
                "voltage_v": 12.45,
                "current_a": 1.35,
                "power_w": 16.81,
                "rpm": 1280.0,
                "vibration_magnitude_g": 0.25,
                "temperature_c": 99.0,
            }
        ]

        out = compute_window_features(readings, window_size=10)
        self.assertEqual(len(out), 1)
        w = out[0]
        self.assertTrue(w["scored"])
        self.assertEqual(w["voltage_v"], 12.45)
        self.assertEqual(w["current_a"], 1.35)
        self.assertEqual(w["rpm"], 1280.0)
        expected_rms = math.sqrt((9 * (0.10 ** 2) + (0.25 ** 2)) / 10.0)
        self.assertAlmostEqual(w["vibration_rms_g"], expected_rms, places=9)

        # Model-facing DataFrame must contain ONLY LIVE_FEATURE_COLUMNS (no temperature_c, no power_w)
        model_df, kept = extract_model_features_df(out)
        self.assertEqual(kept, [0])
        self.assertEqual(list(model_df.columns), list(LIVE_FEATURE_COLUMNS))
        for col in model_df.columns:
            self.assertNotIn("temperature", col)
            self.assertNotIn("power_w", col)

    def test_null_tail_values_stay_null_and_not_imputed(self) -> None:
        # 9 valid frames + 1 tail frame with null voltage_v and null vibration_magnitude_g
        readings = [
            {
                "voltage_v": 12.0,
                "current_a": 1.2,
                "rpm": 1200.0,
                "vibration_magnitude_g": 0.15,
            }
            for _ in range(9)
        ] + [
            {
                "voltage_v": None,
                "current_a": 1.25,
                "rpm": None,
                "vibration_magnitude_g": None,
            }
        ]

        out = compute_window_features(readings, window_size=10)
        self.assertEqual(len(out), 1)
        w = out[0]
        # Window has 90% valid frames so rolling stats exist, but null tail fields MUST stay None
        self.assertIsNone(w["voltage_v"])
        self.assertIsNone(w["rpm"])
        self.assertIsNone(w["vibration_rms_g"])
        self.assertEqual(w["current_a"], 1.25)
        self.assertAlmostEqual(w["voltage_v_rolling_mean_10"], 12.0, places=9)

        # Model extractor must NOT pass incomplete tail-null window into Isolation Forest
        model_df, kept = extract_model_features_df(out)
        self.assertTrue(model_df.empty)
        self.assertEqual(kept, [])


if __name__ == "__main__":
    unittest.main()
