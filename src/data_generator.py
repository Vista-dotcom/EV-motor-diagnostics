
import numpy as np
import pandas as pd

from src.config import (
    HEALTHY_BASELINE,
    HEALTHY_DATA_FILE,
    SIMULATION_SAMPLE_COUNT,
    RANDOM_SEED
)


def generate_motor_data(
    scenario="healthy",
    n_samples=500,
    seed=RANDOM_SEED
):
    """
    Generate simulated EV motor sensor readings.

    Supported scenarios:
    healthy
    high_vibration
    high_temperature
    high_current
    low_rpm
    """

    rng = np.random.default_rng(seed)

    # Generate normal operating readings
    data = {
        "rpm": rng.normal(
            HEALTHY_BASELINE["rpm"], 35, n_samples
        ),
        "vibration_rms_g": rng.normal(
            HEALTHY_BASELINE["vibration_rms_g"],
            0.025, n_samples
        ),
        "temperature_c": rng.normal(
            HEALTHY_BASELINE["temperature_c"],
            2, n_samples
        ),
        "voltage_v": rng.normal(
            HEALTHY_BASELINE["voltage_v"],
            0.15, n_samples
        ),
        "current_a": rng.normal(
            HEALTHY_BASELINE["current_a"],
            0.08, n_samples
        )
    }

    df = pd.DataFrame(data)

    # Introduce an abnormal condition in the
    # final 25% of the generated readings.
    start = int(n_samples * 0.75)

    if scenario == "high_vibration":
        df.loc[start:, "vibration_rms_g"] = rng.normal(
            0.55, 0.04, n_samples - start
        )

    elif scenario == "high_temperature":
        df.loc[start:, "temperature_c"] = rng.normal(
            72, 2, n_samples - start
        )

    elif scenario == "high_current":
        df.loc[start:, "current_a"] = rng.normal(
            2.8, 0.12, n_samples - start
        )

    elif scenario == "low_rpm":
        df.loc[start:, "rpm"] = rng.normal(
            650, 25, n_samples - start
        )

    elif scenario != "healthy":
        raise ValueError(
            f"Unsupported scenario: {scenario}"
        )

    # Prevent physically impossible negative readings
    for column in data:
        df[column] = df[column].clip(lower=0)

    # Generate timestamps
    timestamps = pd.date_range(
        end=pd.Timestamp.now(tz="Asia/Kolkata"),
        periods=n_samples,
        freq="1s"
    )

    df.insert(0, "timestamp", timestamps.astype(str))

    return df


def save_healthy_dataset(n_samples=SIMULATION_SAMPLE_COUNT):
    """
    Generate and save simulated healthy motor readings.
    """

    df = generate_motor_data(
        scenario="healthy",
        n_samples=n_samples
    )

    df.to_csv(
        HEALTHY_DATA_FILE,
        index=False
    )

    return df


if __name__ == "__main__":

    healthy_data = save_healthy_dataset()

    print("MotorGuard AI data generation successful!")
    print("\nGenerated healthy motor readings:")
    print(healthy_data.head())

    print("\nTotal records:", len(healthy_data))
    print("\nSaved to:", HEALTHY_DATA_FILE)
