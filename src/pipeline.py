
import pandas as pd

from src.config import (
    HEALTHY_DATA_FILE,
    MODEL_FILE,
    SCALER_FILE,
    SENSOR_FIELDS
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


def get_model():
    """Load an existing model or train a new one."""

    if MODEL_FILE.exists() and SCALER_FILE.exists():
        print("Loading saved AI model...")
        return load_anomaly_model()

    print("Training new AI model...")

    healthy_data = pd.read_csv(HEALTHY_DATA_FILE)

    return train_anomaly_model(healthy_data)


def process_motor_batch(
    readings,
    model=None,
    scaler=None,
    save_logs=False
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

    reports = []

    # Step 2: Diagnostic interpretation
    for _, row in predictions.iterrows():

        sensor_reading = {
            "timestamp": str(row["timestamp"]),
            **{
                field: float(row[field])
                for field in SENSOR_FIELDS
            }
        }

        report = generate_diagnostic(
            reading=sensor_reading,
            ai_prediction=int(
                row["anomaly_prediction"]
            ),
            anomaly_score=float(
                row["anomaly_score"]
            )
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
