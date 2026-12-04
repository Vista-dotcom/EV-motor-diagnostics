"""Retrain the Isolation Forest (v2) on the live 4-sensor 12-feature set (no temperature)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.config import (
    ANOMALY_CONTAMINATION,
    HEALTHY_DATA_FILE,
    LIVE_DB_PATH,
    LIVE_FEATURE_COLUMNS,
    LIVE_FEATURE_WINDOW,
    MODEL_V2_FILE,
    RANDOM_SEED,
    SCALER_V2_FILE,
)
from src.live_features import compute_window_features, extract_model_features_df
from src.live_store import query_readings


def _load_real_live_sessions(db_path: Path) -> tuple[int, list[list[dict[str, Any]]]]:
    """
    Inspect the live SQLite store for real prototype sessions without modifying it.
    Returns `(session_count, list_of_session_reading_lists)`.
    """
    if not db_path.exists():
        return 0, []

    conn = sqlite3.connect(str(db_path), timeout=5.0)
    try:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        if "sessions" not in tables or "readings" not in tables:
            return 0, []
        session_ids = [
            int(r[0]) for r in conn.execute("SELECT id FROM sessions ORDER BY id ASC;").fetchall()
        ]
    finally:
        conn.close()

    sessions_readings: list[list[dict[str, Any]]] = []
    for sid in session_ids:
        rows = query_readings(sid, path=db_path)
        ok_rows = [r for r in rows if r.get("state") == "ok"]
        if ok_rows:
            sessions_readings.append(ok_rows)

    return len(session_ids), sessions_readings


def _load_synthetic_healthy_frames(csv_path: Path) -> list[dict[str, Any]]:
    """Load synthetic healthy_data.csv frames omitting temperature_c."""
    df = pd.read_csv(csv_path)
    frames: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        frames.append(
            {
                "timestamp_utc": str(row.get("timestamp", "")),
                "voltage_v": float(row["voltage_v"]),
                "current_a": float(row["current_a"]),
                "rpm": float(row["rpm"]),
                "vibration_rms_g": float(row["vibration_rms_g"]),
            }
        )
    return frames


def retrain_v2_model(
    healthy_csv_path: str | Path = HEALTHY_DATA_FILE,
    live_db_path: str | Path = LIVE_DB_PATH,
    model_out_path: str | Path = MODEL_V2_FILE,
    scaler_out_path: str | Path = SCALER_V2_FILE,
    contamination: float = ANOMALY_CONTAMINATION,
    save: bool = True,
) -> dict[str, Any]:
    """
    Build the 12-feature dataset via `live_features.py` and fit v2 scaler + IsolationForest.

    Saves to `models/anomaly_model_v2.pkl` and `models/scaler_v2.pkl` without
    touching existing `anomaly_model.pkl` or `scaler.pkl`.
    """
    csv_path = Path(healthy_csv_path)
    db_path = Path(live_db_path)

    synthetic_frames = _load_synthetic_healthy_frames(csv_path) if csv_path.exists() else []
    real_session_count, real_session_lists = _load_real_live_sessions(db_path)
    real_row_count = sum(len(s) for s in real_session_lists)

    feature_dfs: list[pd.DataFrame] = []

    if synthetic_frames:
        synth_windows = compute_window_features(
            synthetic_frames,
            window_size=LIVE_FEATURE_WINDOW,
        )
        synth_df, _ = extract_model_features_df(synth_windows)
        if not synth_df.empty:
            feature_dfs.append(synth_df)

    # Process each real live session independently (never mix across session boundaries)
    real_windows_used = 0
    for session_rows in real_session_lists:
        sess_windows = compute_window_features(
            session_rows,
            window_size=LIVE_FEATURE_WINDOW,
        )
        sess_df, _ = extract_model_features_df(sess_windows)
        if not sess_df.empty:
            real_windows_used += len(sess_df)
            feature_dfs.append(sess_df)

    if not feature_dfs:
        raise ValueError("No valid scorable windows available for v2 model training.")

    train_df = pd.concat(feature_dfs, ignore_index=True)[LIVE_FEATURE_COLUMNS]

    scaler = StandardScaler()
    scaled_x = scaler.fit_transform(train_df)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(scaled_x)

    # Sanity check on training data
    preds = model.predict(scaled_x)
    scores = -model.decision_function(scaled_x)
    flagged_count = int((preds == -1).sum())
    flagged_fraction = float(flagged_count / len(preds))

    if save:
        model_out = Path(model_out_path)
        scaler_out = Path(scaler_out_path)
        model_out.parent.mkdir(parents=True, exist_ok=True)
        scaler_out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_out)
        joblib.dump(scaler, scaler_out)

    summary = {
        "synthetic_source_file": str(csv_path),
        "synthetic_raw_rows": len(synthetic_frames),
        "real_live_db_exists": db_path.exists(),
        "real_live_sessions": real_session_count,
        "real_live_ok_rows": real_row_count,
        "real_windows_used": real_windows_used,
        "total_training_windows": int(len(train_df)),
        "feature_count": len(LIVE_FEATURE_COLUMNS),
        "feature_names": list(LIVE_FEATURE_COLUMNS),
        "contamination": float(contamination),
        "self_flagged_count": flagged_count,
        "self_flagged_fraction": flagged_fraction,
        "self_score_min": float(scores.min()),
        "self_score_max": float(scores.max()),
        "model_path": str(model_out_path),
        "scaler_path": str(scaler_out_path),
    }
    return summary


def main() -> None:
    summary = retrain_v2_model(save=True)
    print("\n=== MotorGuard AI v2 Live Model Retraining Summary ===")
    print(f"Synthetic source ({summary['synthetic_source_file']}): {summary['synthetic_raw_rows']} raw rows")
    print(
        f"Real live SQLite ({LIVE_DB_PATH}): exists={summary['real_live_db_exists']}, "
        f"sessions={summary['real_live_sessions']}, ok_rows={summary['real_live_ok_rows']}, "
        f"windows_used={summary['real_windows_used']}"
    )
    if summary["real_windows_used"] == 0:
        print("NOTICE: 0 real motor rows available; v2 model trained exclusively on synthetic healthy data.")
    print(f"Total training windows used: {summary['total_training_windows']}")
    print(f"Contamination parameter: {summary['contamination']}")
    print(f"Features ({summary['feature_count']} in canonical order):")
    for idx, name in enumerate(summary["feature_names"], start=1):
        print(f"  {idx:2d}. {name}")
    print(
        f"Self-score sanity check: {summary['self_flagged_count']}/{summary['total_training_windows']} "
        f"flagged ({summary['self_flagged_fraction'] * 100:.2f}%), "
        f"score range [{summary['self_score_min']:.4f}, {summary['self_score_max']:.4f}]"
    )
    print(f"Saved model:  {summary['model_path']}")
    print(f"Saved scaler: {summary['scaler_path']}")


if __name__ == "__main__":
    main()
