
import joblib
import pandas as pd

from src.config import (
    HEALTHY_DATA_FILE,
    LIVE_FEATURE_COLUMNS,
    MODEL_FILE,
    MODEL_V2_FILE,
    SCALER_FILE,
    SCALER_V2_FILE,
    SENSOR_FIELDS,
    USE_LIVE_MODEL,
)

from src.anomaly_detector import (
    train_anomaly_model,
    load_anomaly_model,
    predict_anomalies
)

from src.diagnostics import generate_diagnostic

from src.data_logger import (
    append_motor_reading,
    append_anomaly
)


def get_model(use_live_model=None):
    """Load an existing model or train a new one (or load v2 live model when enabled)."""
    live_mode = USE_LIVE_MODEL if use_live_model is None else bool(use_live_model)

    if live_mode:
        if not MODEL_V2_FILE.exists() or not SCALER_V2_FILE.exists():
            raise FileNotFoundError(
                "Live v2 model/scaler not found. Run `python -m src.retrain_anomaly_model` first."
            )
        return joblib.load(MODEL_V2_FILE), joblib.load(SCALER_V2_FILE)

    if MODEL_FILE.exists() and SCALER_FILE.exists():
        print("Loading saved AI model...")
        return load_anomaly_model()

    print("Training new AI model...")

    healthy_data = pd.read_csv(HEALTHY_DATA_FILE)

    return train_anomaly_model(healthy_data)


def predict_live_windows(window_records, model=None, scaler=None):
    """
    Score windowed live feature dicts using the v2 12-feature Isolation Forest.

    Expects features matching `src.config.LIVE_FEATURE_COLUMNS` in canonical order.
    Skips windows with missing/null model features without imputing, and requires
    3 consecutive raw flags before raising `ai_status == "WARNING"`.
    """
    from src.live_features import extract_model_features_df

    if model is None or scaler is None:
        model, scaler = get_model(use_live_model=True)

    features_df, kept_indices = extract_model_features_df(window_records)
    scored_records = [dict(rec) for rec in window_records]

    for rec in scored_records:
        rec["anomaly_prediction"] = None
        rec["anomaly_score"] = None
        rec["is_anomaly"] = None
        rec["confirmed_anomaly"] = False
        rec["ai_status"] = "INSUFFICIENT_SENSORS"

    if features_df.empty:
        return scored_records

    scaled = scaler.transform(features_df[LIVE_FEATURE_COLUMNS])
    preds = model.predict(scaled)
    scores = -model.decision_function(scaled)

    # Require 3 consecutive raw flags across scored windows before WARNING
    raw_flags = pd.Series((preds == -1).astype(int))
    confirmed_series = (
        raw_flags.rolling(window=3, min_periods=3).sum() >= 3
    ).fillna(False)

    for pos, orig_idx in enumerate(kept_indices):
        pred = int(preds[pos])
        confirmed = bool(confirmed_series.iloc[pos])
        scored_records[orig_idx]["anomaly_prediction"] = pred
        scored_records[orig_idx]["anomaly_score"] = float(scores[pos])
        scored_records[orig_idx]["is_anomaly"] = pred == -1
        scored_records[orig_idx]["confirmed_anomaly"] = confirmed
        scored_records[orig_idx]["ai_status"] = "WARNING" if confirmed else "NORMAL"

    return scored_records


def process_live_batch(
    readings,
    model=None,
    scaler=None,
    thresholds=None,
    window_size=None,
    score_with_ai=True,
):
    """
    Process a list of raw live/4-sensor dicts through live_features, optional v2
    Isolation Forest scoring, and diagnostics.py rule evaluation.
    """
    from src.config import LIVE_FEATURE_WINDOW
    from src.live_features import compute_window_features

    w_size = LIVE_FEATURE_WINDOW if window_size is None else int(window_size)
    readings_list = readings.to_dict(orient="records") if isinstance(readings, pd.DataFrame) else list(readings)
    if not readings_list:
        raise ValueError("No motor readings received.")

    windows = compute_window_features(readings_list, window_size=w_size)

    if not windows:
        # Not enough frames yet for a full window; return raw frames marked unscored
        rows = []
        for idx, raw in enumerate(readings_list):
            ts_val = raw.get("timestamp_utc") or raw.get("timestamp")
            rows.append(
                {
                    **raw,
                    "timestamp": str(ts_val) if ts_val else "",
                    "scored": False,
                    "state": raw.get("state") or "insufficient_sensors",
                    "anomaly_prediction": None,
                    "anomaly_score": None,
                    "is_anomaly": None,
                    "confirmed_anomaly": False,
                    "ai_status": "UNSCORED",
                    "diagnostic_status": "INSUFFICIENT_SENSORS",
                    "diagnostic_reason": f"Need at least {w_size} frames for windowed scoring ({len(readings_list)}/{w_size} available).",
                    "recommendation": "Wait for full telemetry window before AI scoring.",
                }
            )
        return pd.DataFrame(rows)

    if score_with_ai:
        scored_windows = predict_live_windows(windows, model=model, scaler=scaler)
    else:
        scored_windows = []
        for w in windows:
            item = dict(w)
            item["anomaly_prediction"] = None
            item["anomaly_score"] = None
            item["is_anomaly"] = None
            item["confirmed_anomaly"] = False
            item["ai_status"] = "UNSCORED"
            scored_windows.append(item)

    enriched = []
    for pos, w in enumerate(scored_windows):
        raw_tail = readings_list[pos + w_size - 1]
        ts_val = w.get("timestamp_utc") or raw_tail.get("timestamp") or raw_tail.get("timestamp_utc") or ""
        row = dict(w)
        row["timestamp"] = str(ts_val)
        if "sensor_status" not in row and "sensor_status" in raw_tail:
            row["sensor_status"] = raw_tail["sensor_status"]
        if "power_w" not in row and "power_w" in raw_tail:
            row["power_w"] = raw_tail["power_w"]

        has_core = all(row.get(f) is not None for f in ("voltage_v", "current_a", "rpm", "vibration_rms_g"))
        if row.get("state") != "ok" or not has_core:
            row["scored"] = False
            row["state"] = "insufficient_sensors"
            row["diagnostic_status"] = "INSUFFICIENT_SENSORS"
            row["diagnostic_reason"] = (
                "Insufficient sensor data in window; missing readings are preserved as NULL and not imputed."
            )
            row["recommendation"] = "Verify disconnected or intermittent sensors before scoring."
        elif not score_with_ai or row.get("anomaly_prediction") is None:
            report = generate_diagnostic(
                reading={
                    "timestamp": row["timestamp"],
                    "voltage_v": row["voltage_v"],
                    "current_a": row["current_a"],
                    "rpm": row["rpm"],
                    "vibration_rms_g": row["vibration_rms_g"],
                },
                ai_prediction=None,
                anomaly_score=None,
                thresholds=thresholds,
            )
            row["diagnostic_status"] = "UNSCORED" if report["status"] == "NORMAL" else report["status"]
            row["diagnostic_reason"] = report["reason"]
            row["recommendation"] = report["recommendation"]
        else:
            report = generate_diagnostic(
                reading={
                    "timestamp": row["timestamp"],
                    "voltage_v": row["voltage_v"],
                    "current_a": row["current_a"],
                    "rpm": row["rpm"],
                    "vibration_rms_g": row["vibration_rms_g"],
                },
                ai_prediction=-1 if row.get("confirmed_anomaly") else 1,
                anomaly_score=row.get("anomaly_score"),
                thresholds=thresholds,
            )
            row["diagnostic_status"] = report["status"]
            row["diagnostic_reason"] = report["reason"]
            row["recommendation"] = report["recommendation"]

        enriched.append(row)

    return pd.DataFrame(enriched)


def process_motor_batch(
    readings,
    model=None,
    scaler=None,
    save_logs=False,
    thresholds=None
):
    """
    Run readings through the complete MotorGuard AI pipeline.
    """

    if readings.empty:
        raise ValueError("No motor readings received.")

    if model is None or scaler is None:
        model, scaler = get_model()

    # Step 1: AI anomaly detection
    predictions = predict_anomalies(
        readings,
        model,
        scaler
    )

    # Require 3 consecutive Isolation Forest flags (after rolling warmup)
    # before raising an AI WARNING to suppress transient single-sample noise.
    raw_flags = (predictions["anomaly_prediction"] == -1).astype(int)
    warmup_end = min(9, max(0, len(predictions) - 3))
    eligible_flags = raw_flags.where(predictions.index >= warmup_end, 0)
    confirmed_flags = (
        eligible_flags.rolling(window=3, min_periods=3).sum() >= 3
    ).fillna(False)

    reports = []

    # Step 2: Diagnostic interpretation
    for idx, (_, row) in enumerate(predictions.iterrows()):

        sensor_reading = {
            "timestamp": str(row["timestamp"]),
            **{
                field: float(row[field])
                for field in SENSOR_FIELDS
            }
        }

        confirmed_ai = bool(confirmed_flags.iloc[idx])

        report = generate_diagnostic(
            reading=sensor_reading,
            ai_prediction=-1 if confirmed_ai else 1,
            anomaly_score=float(
                row["anomaly_score"]
            ),
            thresholds=thresholds
        )

        report["anomaly_prediction"] = int(
            row["anomaly_prediction"]
        )

        reports.append(report)

        # Step 3: Optional data logging
        if save_logs:

            append_motor_reading(sensor_reading)

            if report["status"] != "NORMAL":
                append_anomaly(report)

    # Step 4: Combine results
    report_df = pd.DataFrame(reports)

    final_results = predictions.copy()

    final_results["confirmed_anomaly"] = confirmed_flags.values

    final_results["ai_status"] = [
        "WARNING" if is_confirmed else "NORMAL"
        for is_confirmed in confirmed_flags
    ]

    final_results["diagnostic_status"] = (
        report_df["status"].values
    )

    final_results["diagnostic_reason"] = (
        report_df["reason"].values
    )

    final_results["recommendation"] = (
        report_df["recommendation"].values
    )

    return final_results


if __name__ == "__main__":

    from src.data_generator import generate_motor_data

    print("\nMOTORGUARD AI - COMPLETE PIPELINE TEST")

    # Load or train AI
    model, scaler = get_model()

    # Generate simulated motor readings
    test_data = generate_motor_data(
        scenario="high_vibration",
        n_samples=200,
        seed=123
    )

    # Run complete pipeline
    results = process_motor_batch(
        readings=test_data,
        model=model,
        scaler=scaler
    )

    print("\nPipeline execution successful!")

    print("Total readings:", len(results))

    print(
        "AI anomalies detected:",
        int(results["is_anomaly"].sum())
    )

    print(
        "Diagnostic warnings:",
        int((results["diagnostic_status"] == "WARNING").sum())
    )

    print("\nLatest diagnostic results:")

    print(
        results[
            [
                "vibration_rms_g",
                "ai_status",
                "diagnostic_status",
                "recommendation"
            ]
        ].tail(5).to_string(index=False)
    )

    print("\nCOMPLETE PIPELINE TEST PASSED!")
