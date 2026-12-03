
import math
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import (
    SENSOR_FIELDS,
    MOTOR_CSV_COLUMNS,
    ANOMALY_CSV_COLUMNS,
    MOTOR_READINGS_FILE,
    ANOMALY_LOG_FILE
)


def _get_timestamp(record):
    """Return supplied timestamp or generate the current timestamp."""

    timestamp = record.get("timestamp")

    if timestamp is None or str(timestamp).strip() == "":
        return datetime.now().astimezone().isoformat()

    parsed = pd.to_datetime(timestamp, errors="coerce")

    if pd.isna(parsed):
        raise ValueError("Invalid timestamp.")

    return str(timestamp)


def _append_csv_row(record, columns, file_path):
    """Append one validated record to a CSV file."""

    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = path.exists() and path.stat().st_size > 0

    if file_exists:
        existing_columns = list(
            pd.read_csv(path, nrows=0).columns
        )

        if existing_columns != columns:
            raise ValueError(
                f"CSV schema mismatch in {path.name}. "
                "Check the existing file columns."
            )

    row_df = pd.DataFrame(
        [record],
        columns=columns
    )

    row_df.to_csv(
        path,
        mode="a",
        header=not file_exists,
        index=False
    )

    return path


def append_motor_reading(
    reading,
    file_path=MOTOR_READINGS_FILE
):
    """
    Validate and save one motor sensor reading.
    """

    if not isinstance(reading, dict):
        raise TypeError("Reading must be a dictionary.")

    missing_fields = [
        field for field in SENSOR_FIELDS
        if field not in reading
    ]

    if missing_fields:
        raise ValueError(
            f"Missing sensor fields: {missing_fields}"
        )

    record = {
        "timestamp": _get_timestamp(reading)
    }

    for field in SENSOR_FIELDS:
        try:
            value = float(reading[field])
        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid numeric value for {field}."
            )

        if not math.isfinite(value):
            raise ValueError(
                f"Non-finite value detected for {field}."
            )

        record[field] = value

    return _append_csv_row(
        record,
        MOTOR_CSV_COLUMNS,
        file_path
    )


def append_anomaly(
    event,
    file_path=ANOMALY_LOG_FILE
):
    """
    Save an anomaly or diagnostic event.
    """

    if not isinstance(event, dict):
        raise TypeError("Event must be a dictionary.")

    required = [
        "status",
        "reason",
        "recommendation"
    ]

    missing = [
        field for field in required
        if field not in event
    ]

    if missing:
        raise ValueError(
            f"Missing anomaly fields: {missing}"
        )

    score = event.get("anomaly_score")

    if score is not None:
        score = float(score)

        if not math.isfinite(score):
            raise ValueError("Invalid anomaly score.")

    record = {
        "timestamp": _get_timestamp(event),
        "status": str(event["status"]),
        "anomaly_score": score,
        "reason": str(event["reason"]),
        "recommendation": str(event["recommendation"])
    }

    return _append_csv_row(
        record,
        ANOMALY_CSV_COLUMNS,
        file_path
    )


def initialize_log_files():
    """
    Create empty log files with correct headers
    when they do not already exist.
    """

    for path, columns in [
        (MOTOR_READINGS_FILE, MOTOR_CSV_COLUMNS),
        (ANOMALY_LOG_FILE, ANOMALY_CSV_COLUMNS)
    ]:

        path.parent.mkdir(parents=True, exist_ok=True)

        if not path.exists():
            pd.DataFrame(
                columns=columns
            ).to_csv(path, index=False)

    print("MotorGuard AI log files initialized.")


if __name__ == "__main__":

    print("MotorGuard AI - Data Logger Test")

    # Use temporary files so test data does not
    # contaminate our actual project datasets.

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_dir = Path(temp_dir)

        motor_file = temp_dir / "motor_readings.csv"
        anomaly_file = temp_dir / "anomaly_logs.csv"

        sample_reading = {
            "timestamp": datetime.now().astimezone().isoformat(),
            "rpm": 1200,
            "vibration_rms_g": 0.15,
            "temperature_c": 38,
            "voltage_v": 12,
            "current_a": 1.2
        }

        sample_event = {
            "timestamp": datetime.now().astimezone().isoformat(),
            "status": "WARNING",
            "anomaly_score": -0.25,
            "reason": "Unusual vibration detected.",
            "recommendation": "Inspect motor mounting."
        }

        append_motor_reading(
            sample_reading,
            motor_file
        )

        append_anomaly(
            sample_event,
            anomaly_file
        )

        # Verify saved records
        motor_df = pd.read_csv(motor_file)
        anomaly_df = pd.read_csv(anomaly_file)

        assert len(motor_df) == 1
        assert len(anomaly_df) == 1

        print("\nMotor reading successfully saved.")
        print(motor_df.to_string(index=False))

        print("\nAnomaly successfully saved.")
        print(anomaly_df.to_string(index=False))

    print("\nDATA LOGGER TEST PASSED!")
