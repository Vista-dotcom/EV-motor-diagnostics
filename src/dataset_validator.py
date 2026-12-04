"""Non-destructive validation and quality-flagging tools for research and prototype datasets."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from src.dataset_adapter import BachaDataset, PaderbornRecording


def _make_flag(
    severity: str,
    code: str,
    channel: str,
    count: int,
    reason: str,
) -> dict[str, Any]:
    return {
        "severity": severity,
        "code": code,
        "channel": channel,
        "count": int(count),
        "reason": reason,
    }


def validate_paderborn_recording(rec: PaderbornRecording) -> dict[str, Any]:
    """
    Validate one Paderborn MATLAB recording without modifying or deleting any values.
    """
    flags: list[dict[str, Any]] = []
    channel_reports: dict[str, dict[str, Any]] = {}

    # Timebase checks
    timebase_reports: dict[int, dict[str, Any]] = {}
    for x_idx, tb in rec.timebases.items():
        t = tb["time"]
        nan_t = int(np.isnan(t).sum())
        inf_t = int(np.isinf(t).sum())
        dup_t = int(pd.Series(t).duplicated().sum()) if t.size > 0 else 0
        diffs = np.diff(t) if t.size > 1 else np.array([], dtype=np.float64)
        non_increasing = int((diffs <= 0).sum()) if diffs.size > 0 else 0
        dt_min = float(np.min(diffs)) if diffs.size > 0 else None
        dt_med = float(np.median(diffs)) if diffs.size > 0 else None
        dt_max = float(np.max(diffs)) if diffs.size > 0 else None
        dt_std = float(np.std(diffs)) if diffs.size > 0 else None

        if nan_t > 0:
            flags.append(_make_flag("ERROR", "missing_time", f"X[{x_idx}]", nan_t, "Time vector contains NaN values."))
        if inf_t > 0:
            flags.append(_make_flag("ERROR", "infinite_time", f"X[{x_idx}]", inf_t, "Time vector contains +/-Inf values."))
        if dup_t > 0:
            flags.append(_make_flag("WARNING", "duplicate_timestamps", f"X[{x_idx}]", dup_t, "Time vector contains duplicate timestamps."))
        if non_increasing > 0:
            flags.append(_make_flag("ERROR", "invalid_time_ordering", f"X[{x_idx}]", non_increasing, "Time vector has non-increasing intervals (dt <= 0)."))
        if not tb["unit"]:
            flags.append(_make_flag("INFO", "missing_time_unit", f"X[{x_idx}]", 1, "MATLAB X.Unit field is empty; seconds inferred from numeric raster/dt."))

        timebase_reports[x_idx] = {
            "length": int(t.size),
            "nan_count": nan_t,
            "inf_count": inf_t,
            "duplicate_timestamps": dup_t,
            "non_increasing_steps": non_increasing,
            "dt_min_s": dt_min,
            "dt_median_s": dt_med,
            "dt_max_s": dt_max,
            "dt_std_s": dt_std,
            "sampling_rate_hz": tb["sampling_rate_hz"],
            "unit": tb["unit"],
        }

    # Signal channel checks
    for ch_name, ch in rec.channels.items():
        vals = ch.values
        nan_cnt = int(np.isnan(vals).sum())
        inf_cnt = int(np.isinf(vals).sum())
        finite_vals = vals[np.isfinite(vals)]
        is_constant = bool(finite_vals.size > 1 and np.ptp(finite_vals) == 0.0)
        length_mismatch = ch.sample_count != ch.time_length

        if nan_cnt > 0:
            flags.append(_make_flag("ERROR", "missing_values", ch_name, nan_cnt, "Signal contains NaN values."))
        if inf_cnt > 0:
            flags.append(_make_flag("ERROR", "infinite_values", ch_name, inf_cnt, "Signal contains +/-Inf values."))
        if length_mismatch:
            flags.append(
                _make_flag(
                    "ERROR",
                    "signal_time_length_mismatch",
                    ch_name,
                    abs(ch.sample_count - ch.time_length),
                    f"Signal length ({ch.sample_count}) != X[{ch.x_index_1based}] length ({ch.time_length}).",
                )
            )
        if is_constant:
            flags.append(
                _make_flag(
                    "WARNING",
                    "constant_signal",
                    ch_name,
                    ch.sample_count,
                    f"Channel '{ch_name}' has zero variance (constant={float(finite_vals[0]):.4g}); expected only on slow/short windows like 5-sample 1 Hz temperature.",
                )
            )
        if not ch.unit:
            flags.append(_make_flag("INFO", "empty_signal_unit", ch_name, 1, f"MATLAB Y('{ch_name}').Unit is empty; physical unit must be sourced from documentation."))

        # Check physically suspicious values (e.g., speed deviation from nominal condition)
        if ch_name == "speed" and rec.nominal_speed_rpm is not None and finite_vals.size > 0:
            med_speed = float(np.median(finite_vals))
            if abs(med_speed - rec.nominal_speed_rpm) > 50.0:
                flags.append(
                    _make_flag(
                        "WARNING",
                        "speed_setpoint_deviation",
                        ch_name,
                        1,
                        f"Median speed {med_speed:.1f} RPM deviates >50 RPM from filename condition ({rec.nominal_speed_rpm} RPM).",
                    )
                )

        if finite_vals.size > 10 and np.std(finite_vals) > 0:
            z = np.abs((finite_vals - np.mean(finite_vals)) / np.std(finite_vals))
            extreme_cnt = int((z > 8.0).sum())
            if extreme_cnt > 0:
                flags.append(
                    _make_flag(
                        "INFO",
                        "extreme_amplitude_spikes",
                        ch_name,
                        extreme_cnt,
                        f"{extreme_cnt} samples exceed |z| > 8; preserved as potential physical transients.",
                    )
                )

        channel_reports[ch_name] = {
            "x_index_1based": ch.x_index_1based,
            "raw_shape": list(ch.raw_shape),
            "sample_count": ch.sample_count,
            "time_length": ch.time_length,
            "length_matches_timebase": not length_mismatch,
            "sampling_rate_hz": ch.sampling_rate_hz,
            "nan_count": nan_cnt,
            "inf_count": inf_cnt,
            "is_constant": is_constant,
            "min": float(np.min(finite_vals)) if finite_vals.size > 0 else None,
            "max": float(np.max(finite_vals)) if finite_vals.size > 0 else None,
            "mean": float(np.mean(finite_vals)) if finite_vals.size > 0 else None,
            "std": float(np.std(finite_vals)) if finite_vals.size > 0 else None,
        }

    return {
        "recording_id": rec.recording_id,
        "source_file": rec.source_file,
        "sha256": rec.sha256,
        "operating_condition": rec.operating_condition,
        "bearing_id": rec.bearing_id,
        "label_status": "HEALTHY_ONLY_K001",
        "timebases": timebase_reports,
        "channels": channel_reports,
        "flag_count": len(flags),
        "flags": flags,
    }


def validate_paderborn_collection(recordings: list[PaderbornRecording]) -> dict[str, Any]:
    """Validate all Paderborn recordings and compute dataset-level summary & provenance."""
    per_recording = [validate_paderborn_recording(r) for r in recordings]
    cond_counts = Counter(r.operating_condition for r in recordings)
    bearing_counts = Counter(r.bearing_id for r in recordings)

    all_flags = [f for r in per_recording for f in r["flags"]]
    error_count = sum(1 for f in all_flags if f["severity"] == "ERROR")
    warning_count = sum(1 for f in all_flags if f["severity"] == "WARNING")
    info_count = sum(1 for f in all_flags if f["severity"] == "INFO")

    return {
        "dataset": "Paderborn K001 Bearing Dataset",
        "recording_count": len(recordings),
        "bearing_distribution": dict(bearing_counts),
        "operating_condition_distribution": dict(sorted(cond_counts.items())),
        "class_imbalance_note": "Single bearing class only (K001 = healthy); unsuitable for supervised fault classification.",
        "error_flags": error_count,
        "warning_flags": warning_count,
        "info_flags": info_count,
        "recordings": per_recording,
    }


def validate_bacha_dataset(ds: BachaDataset) -> dict[str, Any]:
    """
    Validate the Bacha raw ADC CSV without deleting suspicious rows or assuming physical units.
    """
    df = ds.dataframe
    flags: list[dict[str, Any]] = []
    channel_stats: dict[str, dict[str, Any]] = {}

    # Provenance & timestamp absence warning
    flags.append(
        _make_flag(
            "WARNING",
            "no_native_timestamp",
            "ALL",
            len(df),
            "Original raw CSV has no timestamp column; row order reflects concatenated fault scenario text logs sampled at ~10 Hz (delay(100) in dataAcq.ino).",
        )
    )
    flags.append(
        _make_flag(
            "INFO",
            "uncalibrated_adc_codes",
            "ALL",
            len(df),
            "Values in Ia, Ib, VDC, IDC, T1, T2, T3, VD are raw 10-bit Arduino ADC counts (0-1023), not volts, amperes, or degrees Celsius.",
        )
    )

    for col in ds.adc_channels:
        s = pd.to_numeric(df[col], errors="coerce")
        nan_cnt = int(s.isna().sum())
        inf_cnt = int(np.isinf(s.to_numpy(dtype=np.float64)).sum())
        finite = s.dropna()
        out_of_10bit = int(((finite < 0) | (finite > 1023)).sum())
        zero_cnt = int((finite == 0).sum())
        sat_cnt = int((finite == 1023).sum())
        is_constant = bool(finite.nunique() <= 1)

        if nan_cnt > 0:
            flags.append(_make_flag("ERROR", "missing_values", col, nan_cnt, f"Column '{col}' contains {nan_cnt} NaN/non-numeric entries."))
        if inf_cnt > 0:
            flags.append(_make_flag("ERROR", "infinite_values", col, inf_cnt, f"Column '{col}' contains {inf_cnt} infinite values."))
        if out_of_10bit > 0:
            flags.append(_make_flag("WARNING", "out_of_10bit_adc_range", col, out_of_10bit, f"Column '{col}' has {out_of_10bit} values outside 0..1023 10-bit ADC range."))
        if zero_cnt > 0 or sat_cnt > 0:
            flags.append(
                _make_flag(
                    "WARNING",
                    "adc_rail_saturation",
                    col,
                    zero_cnt + sat_cnt,
                    f"Column '{col}' has {zero_cnt} zero-rail (0) and {sat_cnt} max-rail (1023) codes (risk of division-by-zero in Steinhart-Hart NTC formulas).",
                )
            )
        if is_constant:
            flags.append(_make_flag("WARNING", "constant_signal", col, len(df), f"Column '{col}' is constant."))

        channel_stats[col] = {
            "nan_count": nan_cnt,
            "inf_count": inf_cnt,
            "out_of_0_1023": out_of_10bit,
            "zero_rail_count": zero_cnt,
            "max_rail_1023_count": sat_cnt,
            "is_constant": is_constant,
            "min": float(finite.min()) if not finite.empty else None,
            "max": float(finite.max()) if not finite.empty else None,
            "mean": float(finite.mean()) if not finite.empty else None,
            "std": float(finite.std(ddof=0)) if not finite.empty else None,
        }

    # Label distribution & class imbalance
    label_counts = df["FDD"].value_counts().sort_index().to_dict()
    total_rows = len(df)
    min_cls = min(label_counts.values()) if label_counts else 0
    max_cls = max(label_counts.values()) if label_counts else 0
    imbalance_ratio = float(max_cls / min_cls) if min_cls > 0 else None

    if imbalance_ratio is not None and imbalance_ratio > 3.0:
        flags.append(
            _make_flag(
                "WARNING",
                "class_imbalance",
                "FDD",
                total_rows,
                f"Noticeable class imbalance across F0-F8: max/min class ratio = {imbalance_ratio:.2f} (F0={max_cls}, min class={min_cls}).",
            )
        )

    return {
        "dataset": "Bacha PMSM Inverter Fault Dataset (Original Raw CSV)",
        "source_file": ds.source_file,
        "sha256": ds.sha256,
        "row_count": total_rows,
        "column_count": len(ds.raw_columns),
        "raw_columns": ds.raw_columns,
        "sampling_interval_s": 0.1,
        "sampling_rate_hz": 10.0,
        "sampling_rate_provenance": "Derived from dataAcq.ino delay(100); not stored in CSV",
        "label_distribution": {str(k): int(v) for k, v in label_counts.items()},
        "class_imbalance_ratio": imbalance_ratio,
        "channels": channel_stats,
        "flag_count": len(flags),
        "flags": flags,
    }


def validate_prototype_dataset(proto: dict[str, Any]) -> dict[str, Any]:
    """Validate the existing synthetic prototype healthy baseline CSV."""
    df = proto["dataframe"].copy()
    flags: list[dict[str, Any]] = [
        _make_flag(
            "INFO",
            "synthetic_origin",
            "ALL",
            len(df),
            "Prototype healthy_data.csv is synthetic Gaussian data; not validated against physical motor hardware.",
        )
    ]

    ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    bad_ts = int(ts.isna().sum())
    dup_ts = int(ts.dropna().duplicated().sum())
    non_mono = int((ts.dropna().diff().dt.total_seconds() <= 0).sum()) if len(ts.dropna()) > 1 else 0

    if bad_ts > 0:
        flags.append(_make_flag("ERROR", "invalid_timestamps", "timestamp", bad_ts, "Unparseable timestamps."))
    if dup_ts > 0:
        flags.append(_make_flag("WARNING", "duplicate_timestamps", "timestamp", dup_ts, "Duplicate timestamps."))
    if non_mono > 0:
        flags.append(_make_flag("ERROR", "invalid_time_ordering", "timestamp", non_mono, "Non-increasing timestamps."))

    diffs = ts.dropna().diff().dt.total_seconds().dropna()
    dt_med = float(diffs.median()) if not diffs.empty else None
    fs_hz = float(1.0 / dt_med) if (dt_med is not None and dt_med > 0) else None

    channel_stats = {}
    for col in ["rpm", "vibration_rms_g", "temperature_c", "voltage_v", "current_a"]:
        s = pd.to_numeric(df[col], errors="coerce")
        nan_cnt = int(s.isna().sum())
        inf_cnt = int(np.isinf(s.to_numpy(dtype=np.float64)).sum())
        finite = s.dropna()
        if nan_cnt > 0:
            flags.append(_make_flag("ERROR", "missing_values", col, nan_cnt, f"Missing values in {col}."))
        if inf_cnt > 0:
            flags.append(_make_flag("ERROR", "infinite_values", col, inf_cnt, f"Infinite values in {col}."))
        channel_stats[col] = {
            "nan_count": nan_cnt,
            "inf_count": inf_cnt,
            "is_constant": bool(finite.nunique() <= 1),
            "min": float(finite.min()),
            "max": float(finite.max()),
            "mean": float(finite.mean()),
            "std": float(finite.std(ddof=0)),
        }

    return {
        "dataset": "Prototype Synthetic Healthy Baseline",
        "source_file": proto["source_file"],
        "sha256": proto["sha256"],
        "origin": proto["origin"],
        "row_count": len(df),
        "sampling_interval_s": dt_med,
        "sampling_rate_hz": fs_hz,
        "channels": channel_stats,
        "flag_count": len(flags),
        "flags": flags,
    }
