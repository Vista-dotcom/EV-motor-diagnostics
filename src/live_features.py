"""Windowed feature computation from stored raw live telemetry (never imputing missing values)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.anomaly_detector import FEATURE_COLUMNS
from src.config import (
    LIVE_DB_PATH,
    LIVE_FEATURE_COLUMNS,
    LIVE_FEATURE_WINDOW,
    LIVE_SENSOR_FIELDS,
)
from src.live_store import query_readings

# Optional display-only field (never included in LIVE_FEATURE_COLUMNS for ML)
DISPLAY_ONLY_FIELDS = ("power_w",)
RAW_TAIL_FIELDS = ("voltage_v", "current_a", "rpm")
ALL_TRACKED_FIELDS = ("voltage_v", "current_a", "power_w", "rpm", "vibration_magnitude_g")
DEFAULT_REQUIRED_FIELDS = ("voltage_v", "current_a", "rpm", "vibration_magnitude_g")


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def get_live_feature_names(window_size: int = LIVE_FEATURE_WINDOW) -> list[str]:
    """Return canonical ordered feature names for the 4-sensor live model."""
    if window_size == LIVE_FEATURE_WINDOW:
        return list(LIVE_FEATURE_COLUMNS)
    return (
        list(LIVE_SENSOR_FIELDS)
        + [f"{sensor}_rolling_mean_{window_size}" for sensor in LIVE_SENSOR_FIELDS]
        + [f"{sensor}_rolling_std_{window_size}" for sensor in LIVE_SENSOR_FIELDS]
    )


def compute_window_features(
    readings: list[dict[str, Any]],
    window_size: int = LIVE_FEATURE_WINDOW,
    max_missing_fraction: float = 0.5,
    required_fields: tuple[str, ...] = DEFAULT_REQUIRED_FIELDS,
) -> list[dict[str, Any]]:
    """
    Compute windowed RMS vibration, rolling mean/std, and tail-frame passthrough values.

    - Includes the 4 raw tail-frame values (`voltage_v`, `current_a`, `rpm`,
      `vibration_rms_g`) using `LIVE_SENSOR_FIELDS` from `src/config.py`.
    - Never imputes or fabricates missing values; null tail values remain None,
      and null frames are excluded per-field from rolling stats.
    - Never includes `temperature_c`; `power_w` is kept only for display if present
      and is excluded from `LIVE_FEATURE_COLUMNS` / `extract_model_features()`.
    """
    if not isinstance(window_size, int) or window_size < 1:
        raise ValueError("window_size must be a positive integer.")
    if not (0.0 <= max_missing_fraction <= 1.0):
        raise ValueError("max_missing_fraction must be between 0.0 and 1.0.")
    if len(readings) < window_size:
        return []

    model_feature_names = get_live_feature_names(window_size)
    results: list[dict[str, Any]] = []

    for end_idx in range(window_size - 1, len(readings)):
        window = readings[end_idx - window_size + 1 : end_idx + 1]
        tail = window[-1]
        n_frames = len(window)

        valid_values: dict[str, list[float]] = {f: [] for f in ALL_TRACKED_FIELDS}
        null_counts: dict[str, int] = {f: 0 for f in ALL_TRACKED_FIELDS}

        for frame in window:
            for field in ALL_TRACKED_FIELDS:
                if field == "vibration_magnitude_g" and "vibration_magnitude_g" not in frame:
                    val = _finite_float(frame.get("vibration_rms_g"))
                else:
                    val = _finite_float(frame.get(field))
                if val is None:
                    null_counts[field] += 1
                else:
                    valid_values[field].append(val)

        insufficient = any(
            (null_counts[req] / n_frames) > max_missing_fraction
            for req in required_fields
        )

        record: dict[str, Any] = {
            "session_id": tail.get("session_id"),
            "timestamp_utc": tail.get("timestamp_utc"),
            "timestamp_ms": tail.get("timestamp_ms"),
            "frame_count_in_window": n_frames,
            "null_counts": null_counts,
            "scored": not insufficient,
            "state": "insufficient_sensors" if insufficient else "ok",
        }

        # Initialize all canonical model features to None
        for feat_name in model_feature_names:
            record[feat_name] = None

        # Display-only optional power stats (excluded from model feature list)
        for disp_field in DISPLAY_ONLY_FIELDS:
            record[f"{disp_field}_rolling_mean_{window_size}"] = None
            record[f"{disp_field}_rolling_std_{window_size}"] = None

        if insufficient:
            results.append(record)
            continue

        # 1. Tail-frame raw instantaneous passthrough values (None stays None)
        for raw_field in RAW_TAIL_FIELDS:
            record[raw_field] = _finite_float(tail.get(raw_field))

        tail_has_mag = "vibration_magnitude_g" in tail
        tail_vib = (
            _finite_float(tail.get("vibration_magnitude_g"))
            if tail_has_mag
            else _finite_float(tail.get("vibration_rms_g"))
        )

        vib_vals = valid_values["vibration_magnitude_g"]
        if tail_vib is None:
            record["vibration_rms_g"] = None
        elif tail_has_mag and vib_vals:
            vib_arr = np.asarray(vib_vals, dtype=np.float64)
            record["vibration_rms_g"] = float(np.sqrt(np.mean(vib_arr ** 2)))
        else:
            record["vibration_rms_g"] = tail_vib

        # 2. Rolling mean & population std (ddof=0) for all 4 LIVE_SENSOR_FIELDS
        field_to_series = {
            "voltage_v": valid_values["voltage_v"],
            "current_a": valid_values["current_a"],
            "rpm": valid_values["rpm"],
            "vibration_rms_g": vib_vals,
        }
        for sensor in LIVE_SENSOR_FIELDS:
            vals = field_to_series[sensor]
            null_key = "vibration_magnitude_g" if sensor == "vibration_rms_g" else sensor
            if not vals or (null_counts[null_key] / n_frames) > max_missing_fraction:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            record[f"{sensor}_rolling_mean_{window_size}"] = float(np.mean(arr))
            record[f"{sensor}_rolling_std_{window_size}"] = float(np.std(arr, ddof=0))

        # 3. Optional display-only power_w rolling stats (never passed to Isolation Forest)
        for disp_field in DISPLAY_ONLY_FIELDS:
            vals = valid_values[disp_field]
            if not vals or (null_counts[disp_field] / n_frames) > max_missing_fraction:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            record[f"{disp_field}_rolling_mean_{window_size}"] = float(np.mean(arr))
            record[f"{disp_field}_rolling_std_{window_size}"] = float(np.std(arr, ddof=0))

        results.append(record)

    return results


def extract_model_features_df(
    window_records: list[dict[str, Any]],
) -> tuple[pd.DataFrame, list[int]]:
    """
    Extract a DataFrame ordered strictly by `LIVE_FEATURE_COLUMNS` for scorable windows.

    Any window marked `scored=False` or containing None in any of `LIVE_FEATURE_COLUMNS`
    (for example, a null tail frame) is excluded without imputation.
    Returns `(features_df, kept_indices)`.
    """
    rows: list[dict[str, float]] = []
    kept_indices: list[int] = []

    for idx, rec in enumerate(window_records):
        if not rec.get("scored"):
            continue
        vals = {col: _finite_float(rec.get(col)) for col in LIVE_FEATURE_COLUMNS}
        if any(v is None for v in vals.values()):
            continue
        rows.append(vals)  # type: ignore[arg-type]
        kept_indices.append(idx)

    if not rows:
        return pd.DataFrame(columns=list(LIVE_FEATURE_COLUMNS)), []

    return pd.DataFrame(rows, columns=list(LIVE_FEATURE_COLUMNS)), kept_indices


def compute_session_window_features(
    session_id: int,
    window_size: int = LIVE_FEATURE_WINDOW,
    since_ms: int | None = None,
    limit: int | None = None,
    db_path: str | Path = LIVE_DB_PATH,
    max_missing_fraction: float = 0.5,
) -> list[dict[str, Any]]:
    """Query ordered readings for a session from SQLite and compute window features."""
    readings = query_readings(
        session_id=session_id,
        since_ms=since_ms,
        limit=limit,
        path=db_path,
    )
    return compute_window_features(
        readings=readings,
        window_size=window_size,
        max_missing_fraction=max_missing_fraction,
    )


def check_isolation_forest_feature_compatibility(
    window_record: dict[str, Any],
    use_live_model: bool = False,
) -> dict[str, list[str]]:
    """
    Compare window record keys against expected Isolation Forest feature columns.
    """
    available = set(window_record.keys())
    expected = set(LIVE_FEATURE_COLUMNS if use_live_model else FEATURE_COLUMNS)
    return {
        "matched": sorted(expected & available),
        "missing_for_isolation_forest": sorted(expected - available),
        "extra_in_live_features": sorted(available - expected),
    }
