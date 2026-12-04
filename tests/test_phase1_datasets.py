"""Phase 1 dataset ingestion, validation, provenance, and feature-extraction tests."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

from src.config import HEALTHY_DATA_FILE, MODEL_FILE, PROJECT_ROOT, SCALER_FILE
from src.dataset_adapter import (
    BACHA_RAW_COLUMNS,
    ORIGINAL_BACHA_CSV,
    ORIGINAL_PADERBORN_DIR,
    compute_sha256,
    load_bacha_raw_csv,
    load_paderborn_directory,
    load_prototype_healthy_csv,
)
from src.dataset_validator import (
    validate_bacha_dataset,
    validate_paderborn_collection,
    validate_prototype_dataset,
)
from src.feature_extraction import (
    extract_bacha_features,
    extract_paderborn_features,
    extract_prototype_features,
)
from src.generate_dataset_reports import REPORTS_DIR, generate_all_reports


class TestPhase1Datasets(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paderborn_recs = load_paderborn_directory(ORIGINAL_PADERBORN_DIR, include_sha256=False)
        cls.bacha_ds = load_bacha_raw_csv(ORIGINAL_BACHA_CSV, include_sha256=True)
        cls.proto = load_prototype_healthy_csv(HEALTHY_DATA_FILE, include_sha256=True)

    def test_all_80_matlab_files_load(self) -> None:
        self.assertEqual(len(self.paderborn_recs), 80)
        bearings = {r.bearing_id for r in self.paderborn_recs}
        self.assertEqual(bearings, {"K001"})
        conditions = {r.operating_condition for r in self.paderborn_recs}
        self.assertEqual(
            conditions,
            {"N09_M07_F10", "N15_M01_F10", "N15_M07_F04", "N15_M07_F10"},
        )

    def test_paderborn_timebase_associations_preserved(self) -> None:
        expected_xindex = {
            "force": 1,
            "speed": 1,
            "torque": 1,
            "phase_current_1": 2,
            "phase_current_2": 2,
            "vibration_1": 2,
            "temp_2_bearing_module": 3,
        }
        for rec in self.paderborn_recs:
            self.assertEqual(set(rec.channels.keys()), set(expected_xindex.keys()))
            for ch_name, expected_xi in expected_xindex.items():
                ch = rec.channels[ch_name]
                self.assertEqual(ch.x_index_1based, expected_xi, f"{rec.recording_id}:{ch_name}")
                self.assertEqual(ch.sample_count, ch.time_length, f"{rec.recording_id}:{ch_name}")
                if expected_xi == 1:
                    self.assertAlmostEqual(ch.sampling_rate_hz, 4000.0, delta=100.0)
                elif expected_xi == 2:
                    self.assertAlmostEqual(ch.sampling_rate_hz, 64000.0, delta=2000.0)
                elif expected_xi == 3:
                    self.assertAlmostEqual(ch.sampling_rate_hz, 1.0, delta=0.1)

    def test_bacha_raw_csv_shape_and_labels_preserved(self) -> None:
        df = self.bacha_ds.dataframe
        self.assertEqual(self.bacha_ds.row_count, 10892)
        self.assertEqual(self.bacha_ds.raw_columns, BACHA_RAW_COLUMNS)
        self.assertEqual(len(self.bacha_ds.raw_columns), 9)
        expected_counts = {
            "F0": 4295,
            "F1": 692,
            "F2": 1122,
            "F3": 407,
            "F4": 341,
            "F5": 412,
            "F6": 854,
            "F7": 1735,
            "F8": 1034,
        }
        actual_counts = df["FDD"].value_counts().to_dict()
        self.assertEqual(actual_counts, expected_counts)
        # Raw ADC integers preserved without voltage/current conversion
        self.assertTrue((df["Ia"] >= 0).all() and (df["Ia"] <= 1023).all())
        self.assertEqual(df["source_row"].tolist(), list(range(10892)))

    def test_original_files_match_source_hashes(self) -> None:
        src_root = Path(r"D:\Vasista\Hackathons\Investigate EV Motor Monitoring and Fault Detection Dataset\data\data")
        if not src_root.exists():
            self.skipTest("External source folder not available")
        # Check Bacha raw CSV SHA-256
        self.assertEqual(
            compute_sha256(ORIGINAL_BACHA_CSV),
            compute_sha256(src_root / "dataset CSV.csv"),
        )
        # Spot-check first/last MAT files and PDFs
        for fname in ["N09_M07_F10_K001_1.mat", "N15_M07_F10_K001_20.mat", "K001.pdf", "measuring_log_K001.pdf"]:
            self.assertEqual(
                compute_sha256(ORIGINAL_PADERBORN_DIR / fname),
                compute_sha256(src_root / fname),
                f"SHA-256 mismatch for {fname}",
            )

    def test_validation_and_non_deletion(self) -> None:
        pb_val = validate_paderborn_collection(self.paderborn_recs[:4])
        self.assertEqual(pb_val["error_flags"], 0)
        b_val = validate_bacha_dataset(self.bacha_ds)
        self.assertEqual(b_val["row_count"], 10892)
        self.assertGreater(b_val["flag_count"], 0)
        p_val = validate_prototype_dataset(self.proto)
        self.assertEqual(p_val["row_count"], 500)
        self.assertEqual(p_val["origin"], "synthetic")

    def test_feature_extraction_respects_sampling_limits(self) -> None:
        pb_feat = extract_paderborn_features(self.paderborn_recs[:2])
        self.assertEqual(len(pb_feat), 14)
        temp_rows = pb_feat[pb_feat["channel_name"] == "temp_2_bearing_module"]
        self.assertFalse(temp_rows["freq_features_computed"].any())
        vib_rows = pb_feat[pb_feat["channel_name"] == "vibration_1"]
        self.assertTrue(vib_rows["freq_features_computed"].all())

        bacha_feat = extract_bacha_features(self.bacha_ds)
        self.assertEqual(len(bacha_feat), 9 * 8)
        self.assertFalse(bacha_feat["freq_features_computed"].any())

        proto_feat = extract_prototype_features(self.proto)
        self.assertEqual(len(proto_feat), 5)
        self.assertFalse(proto_feat["freq_features_computed"].any())

    def test_reports_exist_and_reproducible(self) -> None:
        expected_files = [
            "dataset_inventory.csv",
            "signal_inventory.csv",
            "validation_report.json",
            "label_distribution.csv",
            "feature_summary.csv",
            "dataset_compatibility_report.md",
        ]
        for fname in expected_files:
            self.assertTrue((REPORTS_DIR / fname).exists(), f"Missing report: {fname}")

        before_hashes = {
            fname: compute_sha256(REPORTS_DIR / fname) for fname in expected_files
        }
        generate_all_reports()
        after_hashes = {
            fname: compute_sha256(REPORTS_DIR / fname) for fname in expected_files
        }
        self.assertEqual(before_hashes, after_hashes)

    def test_existing_prototype_artifacts_present(self) -> None:
        self.assertTrue(MODEL_FILE.exists())
        self.assertTrue(SCALER_FILE.exists())
        self.assertTrue(HEALTHY_DATA_FILE.exists())
        self.assertEqual(len(pd.read_csv(HEALTHY_DATA_FILE)), 500)
        # Confirm validation report JSON parses cleanly
        val_json = json.loads((REPORTS_DIR / "validation_report.json").read_text(encoding="utf-8"))
        self.assertEqual(val_json["paderborn"]["recording_count"], 80)
        self.assertEqual(val_json["bacha"]["row_count"], 10892)


if __name__ == "__main__":
    unittest.main()
