
import math
from datetime import datetime

from src.config import (
    DEMO_THRESHOLDS,
    SENSOR_FIELDS
)


def generate_diagnostic(
    reading,
    ai_prediction=None,
    anomaly_score=None
):
    """
    Interpret sensor readings and AI predictions.

    Returns:
        A diagnostic report containing status,
        reasons and recommended inspection actions.

    Status:
        NORMAL
        WARNING

    Demo thresholds are not validated motor safety limits.
    """

    if not isinstance(reading, dict):
        raise TypeError("Reading must be a dictionary.")

    # Validate required sensor fields
    missing = [
        field for field in SENSOR_FIELDS
        if field not in reading
    ]

    if missing:
        raise ValueError(
            f"Missing sensor fields: {missing}"
        )

    values = {}

    for field in SENSOR_FIELDS:
        try:
            value = float(reading[field])
        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid value for {field}"
            )

        if not math.isfinite(value):
            raise ValueError(
                f"Non-finite value for {field}"
            )

        values[field] = value

    findings = []
    recommendations = []

    # ====================================
    # 1. RPM ANALYSIS
    # ====================================

    if values["rpm"] < DEMO_THRESHOLDS["rpm_min"]:

        findings.append(
            "Motor RPM is below the demonstration threshold."
        )

        recommendations.append(
            "Inspect motor load, supply voltage and RPM sensor alignment."
        )

    # ====================================
    # 2. VIBRATION ANALYSIS
    # ====================================

    if (
        values["vibration_rms_g"]
        > DEMO_THRESHOLDS["vibration_max_g"]
    ):

        findings.append(
            "Unusually high vibration detected."
        )

        recommendations.append(
            "Inspect motor mounting, mechanical balance and sensor attachment."
        )

    # ====================================
    # 3. TEMPERATURE ANALYSIS
    # ====================================

    if (
        values["temperature_c"]
        > DEMO_THRESHOLDS["temperature_max_c"]
    ):

        findings.append(
            "Temperature exceeds the demonstration threshold."
        )

        recommendations.append(
            "Inspect cooling, ventilation and motor operating load."
        )

    # ====================================
    # 4. VOLTAGE ANALYSIS
    # ====================================

    voltage = values["voltage_v"]

    if voltage < DEMO_THRESHOLDS["voltage_min_v"]:

        findings.append(
            "Supply voltage is below the demonstration range."
        )

        recommendations.append(
            "Check the power supply, battery condition and wiring."
        )

    elif voltage > DEMO_THRESHOLDS["voltage_max_v"]:

        findings.append(
            "Supply voltage is above the demonstration range."
        )

        recommendations.append(
            "Verify the power supply and motor voltage rating."
        )

    # ====================================
    # 5. CURRENT ANALYSIS
    # ====================================

    if (
        values["current_a"]
        > DEMO_THRESHOLDS["current_max_a"]
    ):

        findings.append(
            "Motor current exceeds the demonstration threshold."
        )

        recommendations.append(
            "Inspect motor load, driver rating and electrical connections."
        )

    # ====================================
    # 6. AI ANOMALY RESULT
    # ====================================

    if ai_prediction == -1:

        findings.append(
            "Isolation Forest detected an unusual sensor pattern."
        )

        recommendations.append(
            "Compare current readings with the healthy motor baseline."
        )

    # ====================================
    # 7. FINAL DIAGNOSTIC REPORT
    # ====================================

    if findings:

        status = "WARNING"

        reason = " ".join(findings)

        recommendation = " ".join(
            dict.fromkeys(recommendations)
        )

    else:

        status = "NORMAL"

        reason = (
            "No configured demonstration thresholds were exceeded "
            "and the AI model did not flag an anomaly."
        )

        recommendation = (
            "Continue monitoring motor operating conditions."
        )

    timestamp = reading.get(
        "timestamp",
        datetime.now().astimezone().isoformat()
    )

    return {
        "timestamp": str(timestamp),
        "status": status,
        "anomaly_score": anomaly_score,
        "reason": reason,
        "recommendation": recommendation,
        "findings": findings,
        "recommendations": list(
            dict.fromkeys(recommendations)
        )
    }


if __name__ == "__main__":

    print("MOTORGUARD AI - DIAGNOSTICS TEST")

    # Example simulated abnormal reading
    sample_reading = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "rpm": 1200,
        "vibration_rms_g": 0.55,
        "temperature_c": 38,
        "voltage_v": 12,
        "current_a": 1.2
    }

    report = generate_diagnostic(
        reading=sample_reading,
        ai_prediction=-1,
        anomaly_score=0.035
    )

    print("\nDiagnostic status:", report["status"])

    print("\nFindings:")

    for finding in report["findings"]:
        print("-", finding)

    print("\nRecommendations:")

    for recommendation in report["recommendations"]:
        print("-", recommendation)

    print("\nDIAGNOSTICS TEST COMPLETED!")
