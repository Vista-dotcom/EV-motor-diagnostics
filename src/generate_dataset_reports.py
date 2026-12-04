"""Reproducible Phase-1 dataset audit report generator for MotorGuard AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DATA_DIR, HEALTHY_DATA_FILE, PROJECT_ROOT
from src.dataset_adapter import (
    ORIGINAL_BACHA_CSV,
    ORIGINAL_PADERBORN_DIR,
    RESEARCH_DIR,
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

REPORTS_DIR = PROJECT_ROOT / "reports" / "dataset_integration"
PROCESSED_PADERBORN_DIR = DATA_DIR / "processed" / "paderborn"
PROCESSED_BACHA_DIR = DATA_DIR / "processed" / "bacha"


def build_dataset_inventory() -> pd.DataFrame:
    """Build SHA-256 verified file inventory across original, research, and prototype data."""
    rows: list[dict[str, Any]] = []

    def _add_file(path: Path, dataset_group: str, role: str, epistemic_status: str) -> None:
        rows.append(
            {
                "dataset_group": dataset_group,
                "role": role,
                "relative_path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "filename": path.name,
                "extension": path.suffix.lower(),
                "size_bytes": path.stat().st_size,
                "sha256": compute_sha256(path),
                "epistemic_status": epistemic_status,
            }
        )

    for p in sorted(ORIGINAL_PADERBORN_DIR.glob("*")):
        if p.is_file():
            role = "matlab_recording" if p.suffix == ".mat" else "documentation_pdf"
            _add_file(p, "paderborn_k001", role, "VERIFIED_ORIGINAL_IMMUTABLE")

    bacha_orig_dir = DATA_DIR / "original" / "bacha"
    for p in sorted(bacha_orig_dir.rglob("*")):
        if p.is_file():
            role = "raw_csv" if p.suffix == ".csv" else "source_txt_log"
            _add_file(p, "bacha_pmsm", role, "VERIFIED_ORIGINAL_IMMUTABLE")

    for p in sorted(RESEARCH_DIR.rglob("*")):
        if p.is_file():
            role = "converted_csv_variant" if "converted" in p.name or "all_uploaded" in p.name else "research_metadata"
            status = "DERIVED_SUSPECT_VARIANT" if role == "converted_csv_variant" else "VERIFIED_RESEARCH_METADATA"
            _add_file(p, "research_bundle", role, status)

    if HEALTHY_DATA_FILE.exists():
        _add_file(HEALTHY_DATA_FILE, "prototype", "synthetic_healthy_baseline", "SYNTHETIC_PROTOTYPE_DATA")

    return pd.DataFrame(rows)


def build_signal_inventory(
    paderborn_recs: list[Any],
    bacha_ds: Any,
    proto: dict[str, Any],
) -> pd.DataFrame:
    """Build per-channel signal inventory across all three datasets."""
    rows: list[dict[str, Any]] = []

    for rec in paderborn_recs:
        for ch_name, ch in rec.channels.items():
            rows.append(
                {
                    "dataset": "paderborn_k001",
                    "recording_id": rec.recording_id,
                    "source_file": rec.source_file,
                    "channel_name": ch_name,
                    "x_index_1based": ch.x_index_1based,
                    "sample_count": ch.sample_count,
                    "timebase_length": ch.time_length,
                    "sampling_rate_hz": round(ch.sampling_rate_hz, 3) if ch.sampling_rate_hz else None,
                    "unit_in_file": ch.unit if ch.unit else "EMPTY",
                    "epistemic_status": "VERIFIED_MEASUREMENT" if ch.unit else "VERIFIED_SIGNAL_UNIT_UNSPECIFIED_IN_MAT",
                }
            )

    for ch_name in bacha_ds.adc_channels:
        rows.append(
            {
                "dataset": "bacha_pmsm_raw_adc",
                "recording_id": "bacha_raw_all",
                "source_file": bacha_ds.source_file,
                "channel_name": ch_name,
                "x_index_1based": None,
                "sample_count": bacha_ds.row_count,
                "timebase_length": None,
                "sampling_rate_hz": 10.0,
                "unit_in_file": "raw_10bit_adc_code",
                "epistemic_status": "VERIFIED_ADC_COUNTS_RATE_ASSUMED_FROM_INO",
            }
        )

    proto_units = {
        "rpm": "RPM",
        "vibration_rms_g": "g",
        "temperature_c": "degC",
        "voltage_v": "V",
        "current_a": "A",
    }
    for ch_name, unit in proto_units.items():
        rows.append(
            {
                "dataset": "prototype_synthetic_healthy",
                "recording_id": "prototype_healthy_500",
                "source_file": proto["source_file"],
                "channel_name": ch_name,
                "x_index_1based": None,
                "sample_count": proto["row_count"],
                "timebase_length": proto["row_count"],
                "sampling_rate_hz": 1.0,
                "unit_in_file": unit,
                "epistemic_status": "SYNTHETIC_DATA",
            }
        )

    return pd.DataFrame(rows)


def build_label_distribution(
    paderborn_val: dict[str, Any],
    bacha_val: dict[str, Any],
    proto_val: dict[str, Any],
) -> pd.DataFrame:
    """Build verified label & operating-condition distribution table."""
    rows: list[dict[str, Any]] = []

    pb_total = paderborn_val["recording_count"]
    for cond, cnt in paderborn_val["operating_condition_distribution"].items():
        rows.append(
            {
                "dataset": "paderborn_k001",
                "label_type": "operating_condition_healthy_only",
                "label_code": f"K001_{cond}",
                "count": cnt,
                "unit": "recordings",
                "share_pct": round((cnt / pb_total) * 100.0, 2) if pb_total else 0.0,
                "notes": "All 80 recordings belong to healthy bearing K001.",
            }
        )

    b_total = bacha_val["row_count"]
    for code, cnt in bacha_val["label_distribution"].items():
        rows.append(
            {
                "dataset": "bacha_pmsm_raw_adc",
                "label_type": "fdd_inverter_class",
                "label_code": code,
                "count": cnt,
                "unit": "samples",
                "share_pct": round((cnt / b_total) * 100.0, 2) if b_total else 0.0,
                "notes": "Inverter open/short-circuit or half-bridge overheat class (15V PMSM drive).",
            }
        )

    rows.append(
        {
            "dataset": "prototype_synthetic_healthy",
            "label_type": "synthetic_baseline",
            "label_code": "SYNTHETIC_HEALTHY",
            "count": proto_val["row_count"],
            "unit": "samples",
            "share_pct": 100.0,
            "notes": "Synthetic Gaussian data; not real motor measurements.",
        }
    )

    return pd.DataFrame(rows)


def write_compatibility_report_md(
    paderborn_val: dict[str, Any],
    bacha_val: dict[str, Any],
    proto_val: dict[str, Any],
    feat_df: pd.DataFrame,
) -> None:
    """Write dataset_compatibility_report.md explicitly separating verified, derived, assumed, and unknown facts."""
    pb_conds = "\n".join(
        f"  - `{k}`: {v} recordings"
        for k, v in paderborn_val["operating_condition_distribution"].items()
    )
    bacha_labels = "\n".join(
        f"  - `{k}`: {v} samples ({v / bacha_val['row_count'] * 100:.2f}%)"
        for k, v in bacha_val["label_distribution"].items()
    )
    freq_computed_cnt = int(feat_df["freq_features_computed"].sum())

    md = f"""# Dataset Compatibility & Integration Report — MotorGuard AI (Phase 1)

This report documents the Phase-1 ingestion, validation, and exploratory feature audit across all three datasets while keeping existing prototype models (`models/anomaly_model.pkl`, `models/scaler.pkl`) and `data/healthy_data.csv` untouched.

---

## 1. Verified Information (Directly Observed in Files)

### Dataset A — Paderborn Bearing Dataset (`data/original/paderborn/`)
- **Recordings loaded**: {paderborn_val['recording_count']} `.mat` files, all belonging to bearing identifier `K001`.
- **Operating conditions**:
{pb_conds}
- **Native multi-rate structure** (preserved via `Y(i).XIndex`, zero resampling):
  - `X[1]` (~4,000 Hz, ~16,008 samples): `force`, `speed`, `torque`.
  - `X[2]` (~64,000 Hz, ~256,823 samples): `phase_current_1`, `phase_current_2`, `vibration_1`.
  - `X[3]` (~1 Hz, 5 samples): `temp_2_bearing_module`.
- **Validation totals**: `{paderborn_val['error_flags']}` ERROR flags, `{paderborn_val['warning_flags']}` WARNING flags, `{paderborn_val['info_flags']}` INFO flags.

### Dataset B — Bacha PMSM Inverter Fault Dataset (`data/original/bacha/dataset CSV.csv`)
- **Shape**: {bacha_val['row_count']:,} rows × {bacha_val['column_count']} columns (`{', '.join(bacha_val['raw_columns'])}`).
- **Label distribution (`FDD`)**:
{bacha_labels}
- **Class imbalance ratio** (`max/min`): `{bacha_val['class_imbalance_ratio']:.2f}x` (`F0` vs `F4`).
- **Converted variants** (`converted_dataset.csv`, `converted_dataset-2.csv`, `motor_all_uploaded_data.csv`) were archived under `data/research/bacha/` and excluded from ingestion/feature computation.

### Dataset C — Existing Prototype Data (`data/healthy_data.csv`)
- **Shape**: {proto_val['row_count']} rows × 6 columns (`timestamp`, `rpm`, `vibration_rms_g`, `temperature_c`, `voltage_v`, `current_a`).
- **Origin**: Synthetic Gaussian simulation generated by `src/data_generator.py`.

---

## 2. Derived Calculations (Computed by Phase-1 Pipeline)

- **SHA-256 Provenance**: Computed cryptographic digests for every original file in `dataset_inventory.csv`.
- **Timebase Sampling Rates**: Derived from `1 / median(diff(X.Data))` (~4 kHz, ~64 kHz, ~1 Hz in Paderborn).
- **Exploratory Time-Domain Features** (`feature_summary.csv`, {len(feat_df)} channel-level rows): Mean, Std, RMS, Min, Max, Peak-to-Peak, Crest Factor, Skewness, Kurtosis.
- **Conditional Frequency-Domain Features**: Computed on `{freq_computed_cnt}` high-rate Paderborn channels (`>= 100 Hz` and `>= 64` samples); intentionally disabled (`freq_features_computed = False`) on 1 Hz bearing temperature (5 samples), 10 Hz Bacha ADC snapshots, and 1 Hz synthetic prototype readings.

---

## 3. Assumptions & Explicitly Flagged Limitations

- **Bacha 10 Hz sampling rate**: `dataset CSV.csv` has **no timestamp column**. The `10.0 Hz` rate (`0.1 s` interval) is inferred from `delay(100)` in `dataAcq.ino`.
- **Bacha raw values are uncalibrated 10-bit ADC counts (`0–1023`)**: `dataset_conversion_script_v4.py` applies questionable `adc_to_voltage_acs712_100ohm()` scaling and Steinhart-Hart NTC formulas that risk division-by-zero on `0`/`1023` rail codes. Raw ADC counts are preserved without unit conversion.
- **MATLAB empty `Unit` fields**: `X.Unit` and `Y.Unit` strings in the Paderborn `.mat` files are empty; physical meanings rely on the Paderborn documentation (`K001.pdf`, `measuring_log_K001.pdf`).

---

## 4. Unknown Information

- Exact physical meaning of the letter `K` in `K001` and whether `_1.._20` suffixes represent consecutive runs or independent mounts without creator confirmation.
- Exact per-row elapsed clock timing and any skipped serial frames in Bacha's concatenated TXT logs (`fault_scenarios/*.txt`, `NORMAL_OP.txt`).
- Exact calibration curves and shunt/voltage-divider topology used during Bacha `VDC`/`VD` hardware capture.

---

## 5. Prototype Compatibility Assessment (12V Brushed DC Motor)

| Dataset | Compatibility with 12V Brushed DC Prototype | Allowed Role |
|---|---|---|
| **Paderborn (`K001`)** | **Not directly transferable** (healthy bearing only; 64 kHz industrial PMSM rig vs <=1 kHz MPU6050 / DC shunt INA219) | Signal-processing & vibration/order-feature exploration only; **no supervised bearing-fault classification**. |
| **Bacha (`F0`–`F8`)** | **Not directly transferable** (15V 3-phase PMSM inverter faults & 10 Hz uncalibrated ADC codes) | Separate exploratory multi-class inverter-fault classification benchmark; **do not transfer parameters/thresholds to 12V brushed DC motor**. |
| **Prototype (`healthy_data.csv`)** | **Software prototype only** (500 synthetic Gaussian rows) | Kept intact for current Streamlit simulation; **not validated against real hardware measurements**. |
"""
    (REPORTS_DIR / "dataset_compatibility_report.md").write_text(md, encoding="utf-8")


def generate_all_reports() -> dict[str, Any]:
    """Run adapters, validators, and feature extractors and write all Phase-1 reports."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_PADERBORN_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_BACHA_DIR.mkdir(parents=True, exist_ok=True)

    paderborn_recs = load_paderborn_directory(ORIGINAL_PADERBORN_DIR)
    bacha_ds = load_bacha_raw_csv(ORIGINAL_BACHA_CSV)
    proto = load_prototype_healthy_csv(HEALTHY_DATA_FILE)

    paderborn_val = validate_paderborn_collection(paderborn_recs)
    bacha_val = validate_bacha_dataset(bacha_ds)
    proto_val = validate_prototype_dataset(proto)

    inv_df = build_dataset_inventory()
    sig_df = build_signal_inventory(paderborn_recs, bacha_ds, proto)
    lbl_df = build_label_distribution(paderborn_val, bacha_val, proto_val)

    pb_feat = extract_paderborn_features(paderborn_recs)
    bacha_feat = extract_bacha_features(bacha_ds)
    proto_feat = extract_prototype_features(proto)
    feat_df = pd.concat([pb_feat, bacha_feat, proto_feat], ignore_index=True)

    # Save processed exploratory feature tables (non-destructive, separate per dataset)
    pb_feat.to_csv(PROCESSED_PADERBORN_DIR / "paderborn_k001_features.csv", index=False)
    bacha_feat.to_csv(PROCESSED_BACHA_DIR / "bacha_raw_adc_features.csv", index=False)

    # Save audit reports
    inv_df.to_csv(REPORTS_DIR / "dataset_inventory.csv", index=False)
    sig_df.to_csv(REPORTS_DIR / "signal_inventory.csv", index=False)
    lbl_df.to_csv(REPORTS_DIR / "label_distribution.csv", index=False)
    feat_df.to_csv(REPORTS_DIR / "feature_summary.csv", index=False)

    validation_payload = {
        "paderborn": paderborn_val,
        "bacha": bacha_val,
        "prototype": proto_val,
    }
    (REPORTS_DIR / "validation_report.json").write_text(
        json.dumps(validation_payload, indent=2),
        encoding="utf-8",
    )

    write_compatibility_report_md(paderborn_val, bacha_val, proto_val, feat_df)

    return {
        "inventory_rows": len(inv_df),
        "signal_rows": len(sig_df),
        "label_rows": len(lbl_df),
        "feature_rows": len(feat_df),
        "paderborn_recordings": len(paderborn_recs),
        "bacha_rows": bacha_ds.row_count,
        "proto_rows": proto["row_count"],
    }


if __name__ == "__main__":
    summary = generate_all_reports()
    print("Phase 1 dataset integration reports generated:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
