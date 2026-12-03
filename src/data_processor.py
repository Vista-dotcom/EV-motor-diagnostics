
import numpy as np
import pandas as pd

from src.config import (
    SENSOR_FIELDS,
    REQUIRED_FIELDS,
    HEALTHY_DATA_FILE
)


def validate_readings(df):
    """
    Validate and clean incoming motor sensor readings.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if df.empty:
        raise ValueError("Input dataset is empty.")

    # Check required fields
    missing = [
        field for field in REQUIRED_FIELDS
        if field not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required fields: {missing}"
        )

    df = df.copy()

    # Convert timestamps
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
        utc=True
    )

    # Convert sensor fields to numeric values
    for column in SENSOR_FIELDS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        df[column] = df[column].replace(
            [np.inf, -np.inf],
            np.nan
        )

    # Remove records with invalid required values
    df = df.dropna(
        subset=REQUIRED_FIELDS
    )

    # Remove duplicate timestamps
    df = df.drop_duplicates(
        subset=["timestamp"],
        keep="last"
    )

    # Arrange readings chronologically
    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "No valid readings remain after cleaning."
        )

    return df


def extract_features(df, window_size=10):
    """
    Calculate rolling statistical features.

    Raw sensor values are preserved.
    """

    if not isinstance(window_size, int) or window_size < 1:
        raise ValueError(
            "window_size must be a positive integer."
        )

    df = df.copy()

    for column in SENSOR_FIELDS:

        rolling = df[column].rolling(
            window=window_size,
            min_periods=1
        )

        df[f"{column}_rolling_mean_{window_size}"] = (
            rolling.mean()
        )

        df[f"{column}_rolling_std_{window_size}"] = (
            rolling.std(ddof=0)
        )

        df[f"{column}_rolling_min_{window_size}"] = (
            rolling.min()
        )

        df[f"{column}_rolling_max_{window_size}"] = (
            rolling.max()
        )

    return df


def process_readings(df, window_size=10):
    """
    Complete preprocessing pipeline.

    1. Validate data
    2. Clean invalid records
    3. Extract rolling features
    4. Return processed dataset
    """

    cleaned_data = validate_readings(df)

    processed_data = extract_features(
        cleaned_data,
        window_size=window_size
    )

    return processed_data


def load_and_process_csv(
    file_path=HEALTHY_DATA_FILE,
    window_size=10
):
    """
    Load a CSV dataset and process it.
    """

    raw_data = pd.read_csv(file_path)

    return process_readings(
        raw_data,
        window_size=window_size
    )


if __name__ == "__main__":

    print("MotorGuard AI - Data Processor")

    processed = load_and_process_csv()

    print("\nData processing successful!")

    print("Total records:", len(processed))

    print("Total columns:", len(processed.columns))

    print("\nAvailable processed features:")

    print(processed.columns.tolist())

    print("\nLatest processed readings:")

    print(
        processed[
            [
                "rpm",
                "rpm_rolling_mean_10",
                "vibration_rms_g",
                "vibration_rms_g_rolling_std_10",
                "temperature_c"
            ]
        ].tail()
    )
