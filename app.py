"""MotorGuard AI — Dark Industrial Predictive Diagnostics Dashboard."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

import src.config as app_config
from src.config import (
    DEMO_THRESHOLDS,
    LIVE_FEATURE_COLUMNS,
    LIVE_SENSOR_FIELDS,
    RANDOM_SEED,
    SERIAL_PORT,
    USE_LIVE_MODEL,
)
from src.data_generator import generate_motor_data
from src.live_store import query_readings
from src.pipeline import get_model, process_live_batch, process_motor_batch
from ui.charts import (
    build_feature_contribution_chart,
    build_health_gauge,
    build_telemetry_chart,
)
from ui.components import (
    compute_anomaly_explanation,
    compute_presentation_summary,
    format_ist,
    get_data_provenance_text,
    render_alert_feed,
    render_diagnostics_card,
    render_health_panel,
    render_kpi_cards,
    render_mode_banner,
    render_provenance_footer,
    render_raw_data_expander,
    render_risk_panel,
    render_sensor_status_panel,
    render_top_bar,
    render_twin,
)
from ui.theme import SENSOR_META, inject_custom_css, register_plotly_template


# ==========================================
# PAGE & THEME SETUP
# ==========================================

st.set_page_config(
    page_title="MotorGuard AI",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

register_plotly_template()
inject_custom_css()


# ==========================================
# SESSION STATE & THRESHOLD DEFAULTS
# ==========================================

SCENARIO_OPTIONS = {
    "Healthy Motor": "healthy",
    "High Vibration": "high_vibration",
    "High Current": "high_current",
    "Low RPM": "low_rpm",
}

SCENARIO_DEFAULT_METRICS = {
    "healthy": ["vibration_rms_g", "rpm"],
    "high_vibration": ["vibration_rms_g"],
    "high_current": ["current_a"],
    "low_rpm": ["rpm"],
}

MODEL_OPTIONS = {
    "v1 (Legacy 15-feature)": False,
    "v2 (Live 4-sensor 12-feature)": True,
}

UI_THRESHOLD_KEYS = (
    "rpm_min",
    "vibration_max_g",
    "voltage_min_v",
    "voltage_max_v",
    "current_max_a",
)


def _init_session_state() -> None:
    for key in UI_THRESHOLD_KEYS:
        state_key = f"thresh_{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = float(DEMO_THRESHOLDS[key])
    if "sim_tick" not in st.session_state:
        st.session_state["sim_tick"] = 0
    if "last_sim_scenario_key" not in st.session_state:
        st.session_state["last_sim_scenario_key"] = None
    if "use_live_model_choice" not in st.session_state:
        st.session_state["use_live_model_choice"] = (
            "v2 (Live 4-sensor 12-feature)" if USE_LIVE_MODEL else "v1 (Legacy 15-feature)"
        )


def _reset_thresholds() -> None:
    for key in UI_THRESHOLD_KEYS:
        st.session_state[f"thresh_{key}"] = float(DEMO_THRESHOLDS[key])


def _list_live_sessions(db_path: Path) -> list[dict]:
    """Safely list SQLite sessions; returns [] if DB or table does not exist."""
    if not db_path.exists():
        return []
    try:
        conn = sqlite3.connect(str(db_path), timeout=2.0)
        conn.row_factory = sqlite3.Row
        try:
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table';"
                ).fetchall()
            }
            if "sessions" not in tables or "readings" not in tables:
                return []
            rows = conn.execute(
                "SELECT id, motor_id, start_time_utc, end_time_utc FROM sessions ORDER BY id DESC;"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()
    except Exception:
        return []


def _check_esp32_serial_available(port: str | None) -> bool:
    """Return True only if a serial port is configured and can be opened."""
    if not port or not str(port).strip():
        return False
    try:
        import serial

        conn = serial.Serial(port=str(port).strip(), baudrate=115200, timeout=0.2)
        conn.close()
        return True
    except Exception:
        return False


_init_session_state()


# ==========================================
# SIDEBAR CONTROLS
# ==========================================

with st.sidebar:
    st.markdown("### Control Centre")

    model_label = st.radio(
        "Isolation Forest Model",
        options=list(MODEL_OPTIONS.keys()),
        key="use_live_model_choice",
    )
    use_live_model = MODEL_OPTIONS[model_label]
    model_version = "v2" if use_live_model else "v1"

    selected_scenario_label = st.selectbox(
        "Simulation Scenario",
        options=list(SCENARIO_OPTIONS.keys()),
        index=0,
    )

    sample_count = st.select_slider(
        "Sensor Readings Window",
        options=[50, 100, 200, 300, 500],
        value=200,
    )

    esp32_port_input = st.text_input(
        "ESP32 Serial Port (Live ESP32)",
        value=SERIAL_PORT or "",
        placeholder="e.g. COM3 (leave blank if disconnected)",
    )

    st.divider()

    auto_refresh = st.toggle("Auto-refresh Telemetry", value=False)
    refresh_interval = 2
    if auto_refresh:
        refresh_interval = st.select_slider(
            "Refresh Interval (sec)",
            options=[2, 5, 10],
            value=2,
        )

    if st.button("Refresh Snapshot", type="primary", width="stretch"):
        st.session_state["sim_tick"] += 1

    st.divider()

    with st.expander("Alert Thresholds", expanded=False):
        rpm_min = st.number_input(
            "Min Motor Speed (RPM)",
            min_value=100.0,
            max_value=2000.0,
            step=25.0,
            key="thresh_rpm_min",
        )
        vibration_max_g = st.number_input(
            "Max Vibration RMS (g)",
            min_value=0.05,
            max_value=2.0,
            step=0.05,
            format="%.2f",
            key="thresh_vibration_max_g",
        )
        voltage_min_v = st.number_input(
            "Min Supply Voltage (V)",
            min_value=5.0,
            max_value=24.0,
            step=0.5,
            format="%.1f",
            key="thresh_voltage_min_v",
        )
        voltage_max_v = st.number_input(
            "Max Supply Voltage (V)",
            min_value=5.0,
            max_value=48.0,
            step=0.5,
            format="%.1f",
            key="thresh_voltage_max_v",
        )
        current_max_a = st.number_input(
            "Max Phase Current (A)",
            min_value=0.5,
            max_value=20.0,
            step=0.1,
            format="%.1f",
            key="thresh_current_max_a",
        )
        st.button(
            "Reset Defaults",
            on_click=_reset_thresholds,
            width="stretch",
        )

    st.caption("MotorGuard AI · Prototype v2.0")

active_thresholds = {
    **DEMO_THRESHOLDS,
    "rpm_min": float(rpm_min),
    "vibration_max_g": float(vibration_max_g),
    "voltage_min_v": float(voltage_min_v),
    "voltage_max_v": float(voltage_max_v),
    "current_max_a": float(current_max_a),
}


# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource
def load_ai_engine(live_model_flag: bool):
    return get_model(use_live_model=live_model_flag)


try:
    model, scaler = load_ai_engine(use_live_model)
except Exception as error:
    st.error(f"AI model ({model_version}) loading failed: {error}")
    st.stop()


# ==========================================
# SCOPED DASHBOARD BODY RENDERER
# ==========================================

def _render_results_view(
    results: pd.DataFrame,
    mode_key: str,
    active_channels: list[str],
    multiselect_key: str,
    default_selected: list[str],
    score_with_ai: bool,
    now_ist: pd.Timestamp,
) -> None:
    """Render full telemetry view scoped to a single tab without cross-tab leakage."""
    results = results.copy()
    results["timestamp"] = pd.to_datetime(
        results["timestamp"], errors="coerce", utc=True
    ).dt.tz_convert("Asia/Kolkata")

    latest = results.iloc[-1]
    last_update_ist = format_ist(latest["timestamp"]) if pd.notna(latest["timestamp"]) else now_ist
    summary = compute_presentation_summary(
        results, active_thresholds, is_live_mode=(mode_key == "LIVE")
    )

    render_top_bar(
        mode=mode_key,
        last_update_ist=last_update_ist,
        now_ist=now_ist,
    )

    render_sensor_status_panel(results, mode_key)

    hero_left, hero_center, hero_right = st.columns([1, 2, 1])

    with hero_left:
        gauge_fig = build_health_gauge(summary["health_score"], summary["status"])
        render_health_panel(summary, gauge_fig, key_prefix=multiselect_key)

    with hero_center:
        raw_vib = latest.get("vibration_rms_g")
        if raw_vib is None or pd.isna(raw_vib):
            raw_vib = latest.get("vibration_magnitude_g")
        vib_val = None if raw_vib is None or pd.isna(raw_vib) else round(float(raw_vib), 3)
        twin_state = {
            "status": summary["status"],
            "health_score": round(summary["health_score"], 1),
            "rpm": None if pd.isna(latest.get("rpm")) else round(float(latest["rpm"]), 1),
            "vibration_rms_g": vib_val,
            "vibration_magnitude_g": vib_val,
            "voltage_v": None if pd.isna(latest.get("voltage_v")) else round(float(latest["voltage_v"]), 2),
            "current_a": None if pd.isna(latest.get("current_a")) else round(float(latest["current_a"]), 2),
            "fault_type": summary["fault_type"],
            "timestamp_ist": last_update_ist.isoformat(),
        }
        render_twin(twin_state)

    with hero_right:
        render_risk_panel(summary)

    st.markdown('<div class="mg-section-title">Live Sensor Channels</div>', unsafe_allow_html=True)
    render_kpi_cards(results, active_thresholds, fields_to_show=active_channels)

    label_to_field = {SENSOR_META[f]["label"]: f for f in active_channels}
    field_to_label = {f: SENSOR_META[f]["label"] for f in active_channels}

    if multiselect_key not in st.session_state:
        st.session_state[multiselect_key] = [
            field_to_label[f] for f in default_selected if f in field_to_label
        ]

    st.markdown('<div class="mg-section-title">Telemetry History &amp; Anomaly Score</div>', unsafe_allow_html=True)
    selected_labels = st.multiselect(
        "Telemetry Channels",
        options=[field_to_label[f] for f in active_channels],
        key=multiselect_key,
        label_visibility="collapsed",
        placeholder="Select telemetry channels...",
    )
    selected_fields = [label_to_field[lbl] for lbl in selected_labels if lbl in label_to_field]
    telemetry_fig = build_telemetry_chart(results, selected_fields, active_thresholds)
    st.plotly_chart(telemetry_fig, width="stretch", key=f"{multiselect_key}_telemetry_chart")

    st.markdown('<div class="mg-section-title">AI Diagnostics &amp; Feature Attribution</div>', unsafe_allow_html=True)
    contrib_fig = build_feature_contribution_chart(
        latest, active_thresholds, available_fields=active_channels
    )
    explanation_items = compute_anomaly_explanation(
        latest,
        feature_names=list(LIVE_FEATURE_COLUMNS) if use_live_model else None,
        scaler=scaler if score_with_ai else None,
    )
    render_diagnostics_card(
        latest,
        summary,
        contrib_fig,
        explanation_items=explanation_items,
        key_prefix=multiselect_key,
    )

    st.markdown('<div class="mg-section-title">Diagnostic Alert Timeline</div>', unsafe_allow_html=True)
    render_alert_feed(results, active_thresholds)

    render_raw_data_expander(results, key_prefix=multiselect_key)
    render_provenance_footer(get_data_provenance_text(use_live_model, score_with_ai))


def _render_simulation_tab(now_ist: pd.Timestamp) -> None:
    st.subheader("Simulation")
    render_mode_banner("SIMULATION", model_version=model_version, score_with_ai=True)

    scenario_key = SCENARIO_OPTIONS[selected_scenario_label]
    sim_channels = list(LIVE_SENSOR_FIELDS)

    if st.session_state["last_sim_scenario_key"] != (scenario_key, tuple(sim_channels)):
        st.session_state["last_sim_scenario_key"] = (scenario_key, tuple(sim_channels))
        default_fields = [f for f in SCENARIO_DEFAULT_METRICS[scenario_key] if f in sim_channels]
        if not default_fields:
            default_fields = list(sim_channels[:2])
        st.session_state["sim_telemetry_metric_labels"] = [
            SENSOR_META[f]["label"] for f in default_fields
        ]

    seed = RANDOM_SEED + (st.session_state["sim_tick"] % 5)
    if auto_refresh:
        st.session_state["sim_tick"] += 1

    motor_data = generate_motor_data(
        scenario=scenario_key,
        n_samples=sample_count,
        seed=seed,
    )
    if use_live_model:
        results = process_live_batch(
            motor_data,
            model=model,
            scaler=scaler,
            thresholds=active_thresholds,
            score_with_ai=True,
        )
    else:
        results = process_motor_batch(
            readings=motor_data,
            model=model,
            scaler=scaler,
            save_logs=False,
            thresholds=active_thresholds,
        )

    _render_results_view(
        results=results,
        mode_key="SIMULATION",
        active_channels=sim_channels,
        multiselect_key="sim_telemetry_metric_labels",
        default_selected=sim_channels[:2],
        score_with_ai=True,
        now_ist=now_ist,
    )


def _render_live_esp32_tab(now_ist: pd.Timestamp) -> None:
    st.subheader("Live ESP32")
    esp32_score_ai = st.toggle("Enable AI Scoring (Live ESP32)", value=True, key="esp32_score_ai")
    effective_scoring = esp32_score_ai and use_live_model
    render_mode_banner("LIVE", model_version=model_version, score_with_ai=effective_scoring)

    sessions = _list_live_sessions(app_config.LIVE_DB_PATH)
    open_sessions = [s for s in sessions if s.get("end_time_utc") is None]
    serial_ready = _check_esp32_serial_available(esp32_port_input)

    if not open_sessions and not serial_ready:
        st.info(
            "No live hardware connected. Connect an ESP32 serial device or start "
            "`python -m src.live_logger` to stream live frames."
        )
        render_provenance_footer(get_data_provenance_text(use_live_model, effective_scoring))
        return

    if open_sessions:
        active_sid = open_sessions[0]["id"]
        live_rows = query_readings(active_sid, limit=sample_count, path=app_config.LIVE_DB_PATH)
        if not live_rows:
            st.info(f"Live ESP32 session #{active_sid} is open, awaiting first telemetry frame.")
            render_provenance_footer(get_data_provenance_text(use_live_model, effective_scoring))
            return

        if esp32_score_ai and not use_live_model:
            st.warning(
                "v1 legacy model expects the 15-feature legacy schema (incompatible with 4-sensor ESP32 hardware). "
                "Showing raw/unscored diagnostics; switch to v2 model to score live data."
            )

        results = process_live_batch(
            live_rows,
            model=model if effective_scoring else None,
            scaler=scaler if effective_scoring else None,
            thresholds=active_thresholds,
            score_with_ai=effective_scoring,
        )
        _render_results_view(
            results=results,
            mode_key="LIVE",
            active_channels=list(LIVE_SENSOR_FIELDS),
            multiselect_key="esp32_telemetry_metric_labels",
            default_selected=list(LIVE_SENSOR_FIELDS[:2]),
            score_with_ai=effective_scoring,
            now_ist=now_ist,
        )
        return

    st.info(
        f"Serial port `{esp32_port_input}` is reachable, but no active `live_logger` SQLite session is writing yet."
    )
    render_provenance_footer(get_data_provenance_text(use_live_model, effective_scoring))


def _render_live_db_tab(now_ist: pd.Timestamp) -> None:
    st.subheader("Live DB")
    db_score_ai = st.toggle("Enable AI Scoring (Live DB)", value=True, key="db_score_ai")
    effective_scoring = db_score_ai and use_live_model
    render_mode_banner("LIVE", model_version=model_version, score_with_ai=effective_scoring)

    sessions = _list_live_sessions(app_config.LIVE_DB_PATH)
    if not sessions:
        st.info(
            "No logged sessions yet in `data/live/motorguard.db`. "
            "Recorded ESP32 sessions will appear here automatically."
        )
        render_provenance_footer(get_data_provenance_text(use_live_model, effective_scoring))
        return

    sess_labels = {
        f"#{s['id']} · {s['motor_id']} ({s['start_time_utc'][:19]})": s["id"]
        for s in sessions
    }
    chosen_sess = st.selectbox(
        "Recorded Session",
        options=list(sess_labels.keys()),
        key="db_session_select",
    )
    selected_sid = sess_labels[chosen_sess]

    live_rows = query_readings(selected_sid, limit=sample_count, path=app_config.LIVE_DB_PATH)
    if not live_rows:
        st.info(f"No logged readings yet for session #{selected_sid}.")
        render_provenance_footer(get_data_provenance_text(use_live_model, effective_scoring))
        return

    if db_score_ai and not use_live_model:
        st.warning(
            "v1 legacy model expects the 15-feature legacy schema (incompatible with 4-sensor live DB data). "
            "Showing raw/unscored diagnostics; switch to v2 model to score live data."
        )

    results = process_live_batch(
        live_rows,
        model=model if effective_scoring else None,
        scaler=scaler if effective_scoring else None,
        thresholds=active_thresholds,
        score_with_ai=effective_scoring,
    )
    _render_results_view(
        results=results,
        mode_key="LIVE",
        active_channels=list(LIVE_SENSOR_FIELDS),
        multiselect_key="db_telemetry_metric_labels",
        default_selected=list(LIVE_SENSOR_FIELDS[:2]),
        score_with_ai=effective_scoring,
        now_ist=now_ist,
    )


def render_dashboard_body() -> None:
    now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
    tab_sim, tab_esp32, tab_db = st.tabs(["Simulation", "Live ESP32", "Live DB"])

    with tab_sim:
        _render_simulation_tab(now_ist)

    with tab_esp32:
        _render_live_esp32_tab(now_ist)

    with tab_db:
        _render_live_db_tab(now_ist)


if auto_refresh:
    @st.fragment(run_every=refresh_interval)
    def _auto_refresh_fragment() -> None:
        render_dashboard_body()

    _auto_refresh_fragment()
else:
    render_dashboard_body()
