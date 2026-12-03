
import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_generator import generate_motor_data
from src.pipeline import get_model, process_motor_batch
from src.config import SENSOR_FIELDS


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="MotorGuard AI",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ MotorGuard AI")
st.caption(
    "Intelligent EV Motor Failure Detection "
    "& Predictive Diagnostics"
)

st.info(
    "SIMULATION MODE | Data is generated "
    "for software testing. ESP32 integration "
    "will be enabled after hardware validation."
)


# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("Control Centre")

scenario_options = {
    "Healthy Motor": "healthy",
    "High Vibration": "high_vibration",
    "High Temperature": "high_temperature",
    "High Current": "high_current",
    "Low RPM": "low_rpm"
}

selected_scenario = st.sidebar.selectbox(
    "Select Motor Condition",
    list(scenario_options.keys())
)

sample_count = st.sidebar.select_slider(
    "Number of Sensor Readings",
    options=[50, 100, 200, 300, 500],
    value=200
)

run_test = st.sidebar.button(
    "Run Motor Analysis",
    type="primary",
    use_container_width=True
)

st.sidebar.divider()

st.sidebar.caption(
    "MotorGuard AI | Prototype v1.0"
)


# =====================================
# LOAD AI MODEL
# =====================================

@st.cache_resource
def load_ai_engine():
    return get_model()


try:
    with st.spinner("Loading MotorGuard AI..."):
        model, scaler = load_ai_engine()

except Exception as error:
    st.error(f"AI model loading failed: {error}")
    st.stop()


# =====================================
# GENERATE AND PROCESS READINGS
# =====================================

scenario = scenario_options[selected_scenario]

try:
    with st.spinner("Analysing motor behaviour..."):

        motor_data = generate_motor_data(
            scenario=scenario,
            n_samples=sample_count
        )

        results = process_motor_batch(
            readings=motor_data,
            model=model,
            scaler=scaler,
            save_logs=False
        )

except Exception as error:
    st.error(f"Motor analysis failed: {error}")
    st.stop()


# Convert timestamps for visualisation
results["timestamp"] = pd.to_datetime(
    results["timestamp"],
    utc=True
)


# =====================================
# MOTOR HEALTH OVERVIEW
# =====================================

st.subheader("Motor Health Overview")

latest = results.iloc[-1]

status = latest["diagnostic_status"]

if status == "WARNING":
    st.error("⚠️ ABNORMAL MOTOR BEHAVIOUR DETECTED")
else:
    st.success("✅ MOTOR OPERATING NORMALLY IN THIS SIMULATION")


# =====================================
# SENSOR METRIC CARDS
# =====================================

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric(
    "Motor RPM",
    f"{latest['rpm']:.0f}"
)

c2.metric(
    "Vibration",
    f"{latest['vibration_rms_g']:.3f} g"
)

c3.metric(
    "Temperature",
    f"{latest['temperature_c']:.1f} °C"
)

c4.metric(
    "Voltage",
    f"{latest['voltage_v']:.2f} V"
)

c5.metric(
    "Current",
    f"{latest['current_a']:.2f} A"
)

st.divider()


# =====================================
# AI ANALYTICS
# =====================================

st.subheader("AI Analytics")

ai_anomalies = int(results["is_anomaly"].sum())

diagnostic_warnings = int(
    (results["diagnostic_status"] == "WARNING").sum()
)

total_records = len(results)

a, b, c = st.columns(3)

a.metric(
    "AI Anomalies",
    ai_anomalies
)

b.metric(
    "Diagnostic Warnings",
    diagnostic_warnings
)

c.metric(
    "Readings Analysed",
    total_records
)

st.divider()


# =====================================
# SENSOR TREND GRAPHS
# =====================================

st.subheader("Motor Sensor Monitoring")

sensor_names = {
    "rpm": "Motor RPM",
    "vibration_rms_g": "Vibration RMS (g)",
    "temperature_c": "Temperature (°C)",
    "voltage_v": "Voltage (V)",
    "current_a": "Current (A)"
}

tabs = st.tabs([
    "RPM",
    "Vibration",
    "Temperature",
    "Voltage",
    "Current"
])

for tab, sensor in zip(tabs, SENSOR_FIELDS):

    with tab:

        fig = px.line(
            results,
            x="timestamp",
            y=sensor,
            title=sensor_names[sensor]
        )

        fig.update_layout(
            template="plotly_dark",
            height=350,
            xaxis_title="Time",
            yaxis_title=sensor_names[sensor]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

st.divider()


# =====================================
# DIAGNOSTIC REPORT
# =====================================

st.subheader("AI Diagnostic Report")

if status == "WARNING":

    st.warning(
        "The latest reading requires investigation."
    )

    st.write("**Detected observations:**")

    st.write(latest["diagnostic_reason"])

    st.write("**Recommended inspection:**")

    st.write(latest["recommendation"])

else:

    st.success(
        "No configured abnormal condition "
        "was identified in the latest reading."
    )

    st.write(latest["recommendation"])


# =====================================
# ALERT HISTORY
# =====================================

st.subheader("Recent Diagnostic Alerts")

warnings = results[
    results["diagnostic_status"] == "WARNING"
]

if not warnings.empty:

    st.dataframe(
        warnings[
            [
                "timestamp",
                "rpm",
                "vibration_rms_g",
                "temperature_c",
                "current_a",
                "ai_status",
                "diagnostic_reason"
            ]
        ].tail(15),
        use_container_width=True,
        hide_index=True
    )

else:

    st.info("No diagnostic warnings in this simulation.")


# =====================================
# RAW DATA
# =====================================

with st.expander("View Complete Sensor Dataset"):

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )


st.caption(
    "MotorGuard AI | Simulation prototype | "
    "Not validated for real-world motor safety decisions."
)
