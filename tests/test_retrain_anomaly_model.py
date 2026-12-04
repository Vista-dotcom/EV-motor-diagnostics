"""End-to-end tests for v2 4-sensor Isolation Forest retraining and inference."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import joblib

from src.config import LIVE_FEATURE_COLUMNS, MODEL_FILE, MODEL_V2_FILE, SCALER_FILE, SCALER_V2_FILE
from src.live_features import compute_window_features
from src.pipeline import get_model, predict_live_windows
from src.retrain_anomaly_model import retrain_v2_model


class TestRetrainAnomalyModelV2(unittest.TestCase):
    def test_v2_artifacts_exist_and_v1_preserved(self) -> None:
        self.assertTrue(MODEL_FILE.exists())
        self.assertTrue(SCALER_FILE.exists())
        self.assertTrue(MODEL_V2_FILE.exists())
        self.assertTrue(SCALER_V2_FILE.exists())

        m_v1 = joblib.load(MODEL_FILE)
        m_v2 = joblib.load(MODEL_V2_FILE)
        s_v2 = joblib.load(SCALER_V2_FILE)
        self.assertEqual(m_v1.n_features_in_, 15)
        self.assertEqual(m_v2.n_features_in_, 12)
        self.assertEqual(list(s_v2.feature_names_in_), LIVE_FEATURE_COLUMNS)

    def test_retrain_end_to_end_and_score_healthy_sample(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            m_path = Path(tmp) / "anomaly_model_v2.pkl"
            s_path = Path(tmp) / "scaler_v2.pkl"

            summary = retrain_v2_model(
                model_out_path=m_path,
                scaler_out_path=s_path,
                save=True,
            )
            self.assertEqual(summary["feature_count"], 12)
            self.assertEqual(summary["feature_names"], LIVE_FEATURE_COLUMNS)
            self.assertEqual(summary["total_training_windows"], 491)
            self.assertLess(summary["self_flagged_fraction"], 0.02)
            self.assertTrue(m_path.exists())
            self.assertTrue(s_path.exists())

            model_v2 = joblib.load(m_path)
            scaler_v2 = joblib.load(s_path)

            healthy_readings = [
                {
                    "voltage_v": 12.0,
                    "current_a": 1.2,
                    "rpm": 1200.0,
                    "vibration_magnitude_g": 0.15,
                }
                for _ in range(10)
            ]
            windows = compute_window_features(healthy_readings, window_size=10)
            scored = predict_live_windows(windows, model=model_v2, scaler=scaler_v2)
            self.assertEqual(len(scored), 1)
            self.assertEqual(scored[0]["anomaly_prediction"], 1)
            self.assertFalse(scored[0]["is_anomaly"])
            self.assertEqual(scored[0]["ai_status"], "NORMAL")

    def test_get_model_flag_switching(self) -> None:
        m1, _ = get_model(use_live_model=False)
        m2, _ = get_model(use_live_model=True)
        self.assertEqual(m1.n_features_in_, 15)
        self.assertEqual(m2.n_features_in_, 12)


if __name__ == "__main__":
    unittest.main()
