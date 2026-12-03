
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="MotorGuard AI",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ MotorGuard AI")
st.caption("Intelligent EV Motor Failure Detection & Predictive Diagnostics")

st.info("SIMULATION MODE | All readings are simulated, not live motor data.")

# Simulation controls
st.sidebar.header("Motor Simulation")

scenario = st.sidebar.selectbox(
    "Select motor condition",
    [
        "Healthy",
        "High Vibration",
        "High Temperature",
        "High Current",
        "Low RPM"
    ]
)

# Generate healthy training data
rng = np.random.default_rng(42)

columns = [
    "RPM",
    "Vibration (g)",
    "Temperature (°C)",
    "Voltage (V)",
    "Current (A)"
]

healthy = np.column_stack([
    rng.normal(1200, 35, 500),
    rng.normal(0.15, 0.025, 500),
    rng.normal(38, 2, 500),
    rng.normal(12, 0.15, 500),
    rng.normal(1.2, 0.08, 500)
])

# Train anomaly detector
scaler = StandardScaler()
healthy_scaled = scaler.fit_transform(healthy)

model = IsolationForest(
    contamination=0.03,
    random_state=42
)
model.fit(healthy_scaled)

# Generate simulated history
history = healthy[:59].copy()

# Latest motor reading
latest = np.array([1200, 0.15, 38, 12, 1.2])

if scenario == "High Vibration":
    latest[1] = 0.55
elif scenario == "High Temperature":
    latest[2] = 75
elif scenario == "High Current":
    latest[4] = 2.8
elif scenario == "Low RPM":
    latest[0] = 650

history = np.vstack([history, latest])

# Predict anomaly
prediction = model.predict(
    scaler.transform(latest.reshape(1, -1))
)[0]

# Demo diagnostic rules
alerts = []

if latest[1] >= 0.40:
    alerts.append("Unusually high vibration")

if latest[2] >= 65:
    alerts.append("Temperature exceeds demo threshold")

if latest[4] >= 2.3:
    alerts.append("Unusually high current")

if latest[0] <= 800:
    alerts.append("Motor RPM is unusually low")

if alerts:
    status = "CRITICAL"
elif prediction == -1:
    status = "WARNING"
else:
    status = "NORMAL"

# Status display
st.subheader("Motor Health Overview")

if status == "CRITICAL":
    st.error("🔴 CRITICAL — Abnormal readings detected")
elif status == "WARNING":
    st.warning("🟠 WARNING — AI detected unusual behaviour")
else:
    st.success("🟢 NORMAL — No anomaly detected in this simulation")

# Sensor cards
c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Motor RPM", f"{latest[0]:.0f}")
c2.metric("Vibration", f"{latest[1]:.3f} g")
c3.metric("Temperature", f"{latest[2]:.1f} °C")
c4.metric("Voltage", f"{latest[3]:.2f} V")
c5.metric("Current", f"{latest[4]:.2f} A")

st.divider()

# Historical data
df = pd.DataFrame(history, columns=columns)
df.index = np.arange(1, len(df) + 1)
df.index.name = "Sample"

st.subheader("Motor Sensor Monitoring")

tabs = st.tabs(["RPM", "Vibration", "Temperature", "Voltage", "Current"])

for tab, column in zip(tabs, columns):
    with tab:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df.index,
            y=df[column],
            mode="lines",
            name=column,
            line=dict(width=2)
        ))
        fig.update_layout(
            template="plotly_dark",
            height=350,
            xaxis_title="Sample",
            yaxis_title=column
        )
        st.plotly_chart(fig, use_container_width=True)

st.divider()

# Diagnostics
st.subheader("AI Diagnostic Report")

if alerts:
    st.error("Abnormal conditions identified:")
    for alert in alerts:
        st.write("•", alert)

    st.write(
        "Recommendation: Inspect the relevant motor "
        "and sensor measurements."
    )
elif prediction == -1:
    st.warning("AI detected an unusual combination of readings.")
else:
    st.success("Motor readings appear normal in this simulation.")

with st.expander("View raw sensor data"):
    st.dataframe(df, use_container_width=True)

st.caption(
    "MotorGuard AI | Prototype | Simulated data | "
    "Not a validated motor failure prediction system"
)
