"""Reusable dark-industrial UI components for MotorGuard AI."""

from __future__ import annotations

import html
import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.config import (
    HEALTHY_BASELINE,
    HEALTHY_DATA_FILE,
    LIVE_DB_PATH,
    LIVE_FEATURE_COLUMNS,
    LIVE_SENSOR_FIELDS,
    MODEL_FILE,
    MODEL_V2_FILE,
    PROJECT_ROOT,
)
from ui.theme import (
    ACCENT,
    BG,
    BORDER,
    CRIT,
    FONT_MONO,
    FONT_SANS,
    OK,
    PALETTE,
    PANEL,
    SENSOR_META,
    WARN,
    status_color,
)


def _render_html(markup: str) -> None:
    """Strip leading indentation and blank lines so CommonMark never renders HTML as a code block."""
    cleaned = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def format_ist(ts) -> pd.Timestamp:
    """Ensure a timestamp is localized/converted to Asia/Kolkata."""
    parsed = pd.to_datetime(ts)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("UTC")
    return parsed.tz_convert("Asia/Kolkata")


def get_mode_banner_text(
    mode_key: str,
    model_version: str = "v1",
    score_with_ai: bool = True,
) -> str:
    """Return the exact mode banner string required for the active mode/model."""
    if mode_key.upper() != "LIVE":
        return "Simulation (synthetic data)"
    if not score_with_ai:
        return "Live hardware (raw, unscored)"
    if str(model_version).lower() == "v2":
        return "Live hardware — scored by v2 model"
    return "Live hardware — scored by v1 model"


def render_mode_banner(
    mode_key: str,
    model_version: str = "v1",
    score_with_ai: bool = True,
) -> str:
    """Render the persistent, high-visibility top mode banner and return its text."""
    text = get_mode_banner_text(mode_key, model_version, score_with_ai)
    is_live = mode_key.upper() == "LIVE"
    if not is_live:
        accent = ACCENT
        sub = "Synthetic telemetry generated locally; not physical motor measurements"
    elif not score_with_ai:
        accent = WARN
        sub = "Displaying raw SQLite telemetry without Isolation Forest scoring"
    else:
        accent = OK if model_version == "v2" else WARN
        sub = f"Active ML scorer: Isolation Forest {model_version}"

    _render_html(
        f"""
        <div class="mg-mode-banner" style="background: {accent}14; border-color: {accent}55; border-left-color: {accent}; color: {PALETTE['text_primary']};">
            <div style="display:flex; align-items:center; gap:0.55rem;">
                <span class="mg-dot" style="background:{accent}; box-shadow:0 0 8px {accent};"></span>
                <span>{html.escape(text)}</span>
            </div>
            <span class="mono" style="font-size:0.70rem; color:{PALETTE['text_secondary']}; font-weight:500;">
                {html.escape(sub)}
            </span>
        </div>
        """
    )
    return text


def build_sensor_status_items(results: pd.DataFrame, mode_key: str) -> list[dict[str, str]]:
    """
    Build per-sensor connection status for the 4 hardware sensors.

    In Live mode, reads `sensor_status` and value presence from the latest row.
    In Simulation mode, reports 'Simulated' (does not fabricate physical connection).
    """
    sensors = [
        ("voltage_v", "Voltage", "INA219", "ina219"),
        ("current_a", "Current", "INA219", "ina219"),
        ("rpm", "RPM", "IR Sensor", "ir_rpm"),
        ("vibration_rms_g", "Vibration", "MPU6050", "mpu6050"),
    ]

    latest = results.iloc[-1] if not results.empty else pd.Series(dtype=object)
    is_live = mode_key.upper() == "LIVE"

    raw_status = latest.get("sensor_status") if is_live else None
    if isinstance(raw_status, str):
        try:
            raw_status = json.loads(raw_status)
        except json.JSONDecodeError:
            raw_status = {}
    if not isinstance(raw_status, dict):
        raw_status = {}

    items: list[dict[str, str]] = []
    for field, label, hw_name, status_key in sensors:
        if not is_live:
            items.append(
                {
                    "field": field,
                    "label": label,
                    "hardware": hw_name,
                    "status_text": "Simulated",
                    "state": "SIMULATED",
                }
            )
            continue

        val = latest.get(field)
        has_val = val is not None and pd.notna(val)
        fw_flag = str(raw_status.get(status_key, "")).lower()

        if fw_flag == "ok" and has_val:
            items.append(
                {
                    "field": field,
                    "label": label,
                    "hardware": hw_name,
                    "status_text": "Connected",
                    "state": "OK",
                }
            )
        elif fw_flag == "ok" and not has_val:
            items.append(
                {
                    "field": field,
                    "label": label,
                    "hardware": hw_name,
                    "status_text": "Null Value",
                    "state": "DISCONNECTED",
                }
            )
        else:
            items.append(
                {
                    "field": field,
                    "label": label,
                    "hardware": hw_name,
                    "status_text": "Disconnected",
                    "state": "DISCONNECTED",
                }
            )
    return items


def render_sensor_status_panel(results: pd.DataFrame, mode_key: str) -> list[dict[str, str]]:
    """Render the 4-channel hardware sensor status strip."""
    items = build_sensor_status_items(results, mode_key)
    chips_html = ['<div class="mg-sensor-strip">']
    for item in items:
        col_hex = status_color(item["state"])
        chips_html.append(
            f"""
            <div class="mg-sensor-chip" style="border-left: 3px solid {col_hex};">
                <div>
                    <div class="mg-sensor-name">{html.escape(item['label'])}</div>
                    <div class="mg-sensor-hw">{html.escape(item['hardware'])}</div>
                </div>
                <span class="mg-sensor-badge" style="background:{col_hex}1F; color:{col_hex}; border:1px solid {col_hex}55;">
                    {html.escape(item['status_text'])}
                </span>
            </div>
            """
        )
    chips_html.append("</div>")
    _render_html("\n".join(chips_html))
    return items


def _channel_state(field: str, value: float, thresholds: dict) -> str:
    """Return OK, WARN, or CRIT for a single sensor value against thresholds."""
    if field == "rpm":
        rpm_min = float(thresholds["rpm_min"])
        if value < rpm_min:
            return "CRIT"
        if value < rpm_min * 1.12:
            return "WARN"
        return "OK"

    if field == "voltage_v":
        vmin = float(thresholds["voltage_min_v"])
        vmax = float(thresholds["voltage_max_v"])
        span = max(vmax - vmin, 0.5)
        if value < vmin or value > vmax:
            return "CRIT"
        if value < vmin + 0.1 * span or value > vmax - 0.1 * span:
            return "WARN"
        return "OK"

    max_key = {
        "vibration_rms_g": "vibration_max_g",
        "current_a": "current_max_a",
    }[field]
    limit = float(thresholds[max_key])
    if value > limit:
        return "CRIT"
    if value >= limit * 0.85:
        return "WARN"
    return "OK"


def _is_insufficient_row(row: pd.Series) -> bool:
    """Return True whenever a row represents unscored / insufficient-sensor state."""
    raw_state = str(row.get("state", "") or "").lower()
    diag_status = str(row.get("diagnostic_status", "") or "").upper()
    scored_val = row.get("scored")
    if raw_state in {"insufficient_sensors", "disconnected"}:
        return True
    if diag_status in {"INSUFFICIENT_SENSORS", "DISCONNECTED"}:
        return True
    if scored_val is False or (isinstance(scored_val, (bool, np.bool_)) and not bool(scored_val)):
        return True
    return False


def compute_presentation_summary(
    results: pd.DataFrame,
    thresholds: dict,
    is_live_mode: bool = False,
) -> dict:
    """
    Derive presentation-level KPIs from pipeline outputs without altering ML logic.

    Never returns a HEALTHY/green verdict when state == 'insufficient_sensors' or scored == False.
    """
    latest = results.iloc[-1]
    warnings_df = results[results["diagnostic_status"] == "WARNING"]
    warning_count = len(warnings_df)
    confirmed_ai_count = (
        int(results["confirmed_anomaly"].fillna(False).astype(bool).sum())
        if "confirmed_anomaly" in results.columns
        else 0
    )

    # Distinct non-healthy handling for insufficient_sensors / scored=False
    if _is_insufficient_row(latest):
        return {
            "health_score": 0.0,
            "status": "INSUFFICIENT SENSORS",
            "failure_risk": None,
            "ttf_text": "Unavailable — Unscored",
            "fault_type": "Insufficient Sensors (Scoring Skipped)",
            "confidence": 0.0,
            "warning_count": warning_count,
            "confirmed_ai_count": confirmed_ai_count,
            "breaches": [],
            "latest_score": None,
            "is_insufficient": True,
        }

    if str(latest.get("diagnostic_status", "")).upper() == "UNSCORED":
        return {
            "health_score": 0.0,
            "status": "UNSCORED",
            "failure_risk": None,
            "ttf_text": "Raw Mode (AI Disabled)",
            "fault_type": "AI Scoring Disabled",
            "confidence": 0.0,
            "warning_count": warning_count,
            "confirmed_ai_count": confirmed_ai_count,
            "breaches": [],
            "latest_score": None,
            "is_insufficient": False,
        }

    available_fields = [
        f for f in LIVE_SENSOR_FIELDS if f in latest.index and pd.notna(latest[f])
    ]

    breaches = []
    near_limits = []
    for field in available_fields:
        st_state = _channel_state(field, float(latest[field]), thresholds)
        if st_state == "CRIT":
            breaches.append(field)
        elif st_state == "WARN":
            near_limits.append(field)

    raw_score = latest.get("anomaly_score")
    latest_score = float(raw_score) if raw_score is not None and pd.notna(raw_score) else 0.0
    latest_confirmed_ai = bool(latest.get("confirmed_anomaly", False))

    margin_ratios = {}
    for field in available_fields:
        val = float(latest[field])
        base = float(HEALTHY_BASELINE[field])
        if field == "rpm":
            span = max(abs(base - float(thresholds["rpm_min"])), 1.0)
        elif field == "voltage_v":
            span = max(
                (float(thresholds["voltage_max_v"]) - float(thresholds["voltage_min_v"])) / 2.0,
                0.2,
            )
        elif field == "vibration_rms_g":
            span = max(float(thresholds["vibration_max_g"]) - base, 0.05)
        else:
            span = max(float(thresholds["current_max_a"]) - base, 0.1)
        margin_ratios[field] = abs(val - base) / span

    max_ratio = max(margin_ratios.values()) if margin_ratios else 0.0
    mean_ratio = float(np.mean(list(margin_ratios.values()))) if margin_ratios else 0.0

    penalty = (mean_ratio * 18.0) + (max(0.0, max_ratio - 0.5) * 38.0)
    if breaches:
        penalty += 18.0 * len(breaches)
    if latest_confirmed_ai:
        penalty += 12.0 + max(0.0, latest_score) * 40.0
    if warning_count > 0 and not breaches and not latest_confirmed_ai:
        penalty += min(15.0, warning_count * 1.5)

    health_score = float(np.clip(100.0 - penalty, 8.0, 99.0))

    if breaches or latest_confirmed_ai:
        if len(breaches) >= 2 or max_ratio >= 1.25 or (breaches and latest_confirmed_ai):
            overall_status = "CRITICAL"
        else:
            overall_status = "WARNING"
    elif warning_count > 0 or near_limits:
        overall_status = "WARNING"
    else:
        overall_status = "HEALTHY"
        health_score = max(health_score, 90.0)

    if overall_status == "HEALTHY":
        failure_risk = float(np.clip((100.0 - health_score) * 0.45, 1.0, 5.0))
    else:
        failure_risk = float(np.clip(100.0 - health_score + 8.0, 18.0, 96.0))

    if is_live_mode:
        ttf_text = "Not estimated (Live telemetry)"
    elif overall_status == "HEALTHY":
        ttf_text = "> 500 hrs (Nominal)"
    elif overall_status == "WARNING":
        est_hours = max(4.0, round(health_score * 0.35, 1))
        ttf_text = f"~{est_hours:.1f} hrs (Inspect)"
    else:
        est_hours = max(0.5, round(health_score * 0.08, 1))
        ttf_text = f"~{est_hours:.1f} hrs (Urgent)"

    fault_labels = {
        "vibration_rms_g": "Mechanical Unbalance / Bearing Wear",
        "current_a": "Overcurrent / Winding Load Surge",
        "rpm": "Under-Speed / Torque Stall Risk",
        "voltage_v": "Supply Bus Voltage Instability",
    }

    if breaches:
        dominant = max(breaches, key=lambda f: margin_ratios[f])
        fault_type = fault_labels[dominant]
        conf_base = 84.0 + min(13.0, max_ratio * 6.5)
        if latest_confirmed_ai:
            conf_base += 2.0
        confidence = float(np.clip(conf_base, 75.0, 98.0))
    elif latest_confirmed_ai or warning_count > 0:
        dominant = max(margin_ratios, key=lambda f: margin_ratios[f]) if margin_ratios else "vibration_rms_g"
        fault_type = f"Multivariate Drift ({SENSOR_META[dominant]['short_label']})"
        confidence = float(np.clip(72.0 + max(0.0, latest_score) * 80.0, 65.0, 92.0))
    else:
        fault_type = "None Detected"
        confidence = float(np.clip(95.0 + (health_score - 90.0) * 0.4, 94.0, 99.0))

    return {
        "health_score": health_score,
        "status": overall_status,
        "failure_risk": failure_risk,
        "ttf_text": ttf_text,
        "fault_type": fault_type,
        "confidence": confidence,
        "warning_count": warning_count,
        "confirmed_ai_count": confirmed_ai_count,
        "breaches": breaches,
        "latest_score": latest_score,
        "is_insufficient": False,
    }


def compute_anomaly_explanation(
    latest_row: pd.Series,
    feature_names: list[str] | None = None,
    scaler: Any = None,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """
    Identify top contributing features by standardized deviation from rolling mean
    or fitted StandardScaler mean/scale.
    """
    candidates = feature_names or list(LIVE_FEATURE_COLUMNS)
    # Build scaler lookup if available
    scaler_stats: dict[str, tuple[float, float]] = {}
    if scaler is not None and hasattr(scaler, "mean_") and hasattr(scaler, "scale_"):
        names = getattr(scaler, "feature_names_in_", candidates)
        for name, mean_v, scale_v in zip(names, scaler.mean_, scaler.scale_):
            scaler_stats[str(name)] = (float(mean_v), max(float(scale_v), 1e-6))

    items: list[dict[str, Any]] = []
    # Check base channels first against their rolling mean/std and/or scaler
    base_channels = [
        f for f in ("voltage_v", "current_a", "rpm", "vibration_rms_g")
        if f in latest_row.index and pd.notna(latest_row[f])
    ]
    for ch in base_channels:
        val = float(latest_row[ch])
        rm_key = f"{ch}_rolling_mean_10"
        rs_key = f"{ch}_rolling_std_10"
        rm_val = latest_row.get(rm_key)
        rs_val = latest_row.get(rs_key)

        if ch in scaler_stats:
            ref_mean, ref_scale = scaler_stats[ch]
            z_scaler = abs(val - ref_mean) / ref_scale
        else:
            ref_mean = float(HEALTHY_BASELINE.get(ch, val))
            z_scaler = 0.0

        if rm_val is not None and pd.notna(rm_val) and rs_val is not None and pd.notna(rs_val):
            rm_f = float(rm_val)
            rs_f = max(float(rs_val), 1e-4)
            z_rolling = abs(val - rm_f) / rs_f
            ref_label = f"10-pt avg {SENSOR_META[ch]['fmt'].format(rm_f)}"
        else:
            z_rolling = 0.0
            ref_label = f"baseline {SENSOR_META[ch]['fmt'].format(ref_mean)}"

        z_score = max(z_scaler, z_rolling)
        items.append(
            {
                "feature": ch,
                "label": SENSOR_META[ch]["label"],
                "value_str": f"{SENSOR_META[ch]['fmt'].format(val)} {SENSOR_META[ch]['unit']}",
                "ref_str": ref_label,
                "z_score": float(z_score),
            }
        )

    items.sort(key=lambda x: x["z_score"], reverse=True)
    return items[:top_k]


def render_top_bar(
    mode: str,
    last_update_ist: pd.Timestamp,
    now_ist: pd.Timestamp,
) -> None:
    """Render the industrial top bar with logo, mode pill, IST clock, and last-update time."""
    is_live = mode.upper() == "LIVE"
    mode_label = "LIVE TELEMETRY" if is_live else "SIMULATION"
    mode_color = OK if is_live else ACCENT

    now_time_str = now_ist.strftime("%H:%M:%S IST")
    now_date_str = now_ist.strftime("%d %b %Y")
    upd_str = last_update_ist.strftime("%H:%M:%S IST")

    logo_svg = f"""
    <svg width="34" height="34" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect x="1" y="1" width="34" height="34" rx="8" fill="{BG}" stroke="{BORDER}" stroke-width="1.5"/>
      <circle cx="18" cy="18" r="8.5" stroke="{ACCENT}" stroke-width="2" stroke-dasharray="4 2.5"/>
      <circle cx="18" cy="18" r="3.5" fill="{ACCENT}"/>
      <path d="M18 5V8.5M18 27.5V31M5 18H8.5M27.5 18H31" stroke="{PALETTE['text_secondary']}" stroke-width="1.8" stroke-linecap="round"/>
    </svg>
    """

    _render_html(
        f"""
        <div class="mg-topbar">
            <div class="mg-brand">
                {logo_svg}
                <div>
                    <div class="mg-brand-title">MotorGuard AI</div>
                    <div class="mg-brand-sub">EV Traction Motor Predictive Diagnostics &amp; Anomaly Telemetry</div>
                </div>
            </div>
            <div class="mg-topbar-right">
                <div class="mg-pill" style="border-color: {mode_color}55; color: {mode_color};">
                    <span class="mg-dot" style="background: {mode_color}; box-shadow: 0 0 8px {mode_color};"></span>
                    <span>{mode_label}</span>
                </div>
                <div class="mg-clock-box">
                    <div class="mg-clock-main">{now_time_str} &middot; {now_date_str}</div>
                    <div class="mg-clock-sub">Last update: {upd_str}</div>
                </div>
            </div>
        </div>
        """
    )


def render_health_panel(summary: dict, gauge_fig, key_prefix: str = "default") -> None:
    """Render left hero column: health score gauge (0-100) + status badge."""
    st_label = summary["status"]
    col_hex = status_color(st_label)

    _render_html(
        f"""
        <div class="mg-panel" style="border-bottom-left-radius: 0; border-bottom-right-radius: 0; border-bottom: none; padding-bottom: 0.25rem;">
            <div class="mg-panel-header" style="margin-bottom: 0;">
                <span class="mg-panel-label">Motor Health Index</span>
                <span class="mg-status-badge" style="background: {col_hex}1F; color: {col_hex}; border: 1px solid {col_hex}55;">
                    {html.escape(st_label)}
                </span>
            </div>
        </div>
        """
    )
    st.plotly_chart(
        gauge_fig,
        width="stretch",
        config={"displayModeBar": False},
        key=f"{key_prefix}_health_gauge",
    )


TWIN_JS_FILE = PROJECT_ROOT.parent / "motor-twin-preview" / "3d.js"
THREE_JS_FILE = PROJECT_ROOT / "assets" / "three.min.js"


def _load_embedded_script(path: Path, label: str) -> str:
    """Read a local JS asset and escape closing script tags for safe inline embedding."""
    if not path.exists():
        raise FileNotFoundError(f"{label} script not found: {path}")
    raw_js = path.read_text(encoding="utf-8")
    return re.sub(r"</script", r"<\\/script", raw_js, flags=re.IGNORECASE)


def _finite_number(value: Any) -> float | None:
    """Convert numeric sensor value to finite float, preserving missing/null as None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def build_twin_html(state: dict) -> str:
    """Build self-contained HTML bundle embedding Three.js r128 + MotorTwin 3D viewport with live state."""
    rpm_val = _finite_number(state.get("rpm"))
    raw_vib = state.get("vibration_rms_g")
    if raw_vib is None or pd.isna(raw_vib):
        raw_vib = state.get("vibration_magnitude_g")
    if raw_vib is None or pd.isna(raw_vib):
        raw_vib = state.get("vibration_g")
    vib_val = _finite_number(raw_vib)
    volt_val = _finite_number(state.get("voltage_v"))
    curr_val = _finite_number(state.get("current_a"))

    any_missing = any(v is None for v in (rpm_val, vib_val, volt_val, curr_val))
    raw_status = str(state.get("status", "INSUFFICIENT SENSORS")).upper().replace("_", " ")
    if any_missing and raw_status not in {"INSUFFICIENT SENSORS", "DISCONNECTED"}:
        status = "INSUFFICIENT SENSORS"
    else:
        status = raw_status

    accent_hex = status_color(status)
    rpm_txt = f"{rpm_val:.0f}" if rpm_val is not None else "—"
    vib_txt = f"{vib_val:.3f}g" if vib_val is not None else "—"
    raw_fault = state.get("fault_type", "None Detected")
    if any_missing and str(raw_fault) in {"None Detected", "", "None"}:
        raw_fault = "Insufficient Sensors (Missing Channel)"
    fault_label = html.escape(str(raw_fault))

    twin_payload = {
        "status": status,
        "health_score": state.get("health_score"),
        "rpm": rpm_val,
        "vibration_g": vib_val,
        "vibration_rms_g": vib_val,
        "vibration_magnitude_g": vib_val,
        "voltage_v": volt_val,
        "current_a": curr_val,
        "fault": state.get("fault") or (None if str(raw_fault) == "None Detected" else str(raw_fault)),
        "fault_type": str(raw_fault),
        "timestamp_ist": state.get("timestamp_ist"),
    }
    state_json = json.dumps(twin_payload, default=str).replace("</", "<\\/")
    three_js = _load_embedded_script(THREE_JS_FILE, "Three.js r128")
    twin_js = _load_embedded_script(TWIN_JS_FILE, "MotorTwin 3D")

    shell = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        html, body {{
          width: 100%; height: 100%; background: {PANEL};
          color: {PALETTE['text_primary']}; font-family: {FONT_SANS}; overflow: hidden;
        }}
        .twin-frame {{
          position: relative; width: 100%; height: 298px;
          background: radial-gradient(circle at 50% 48%, {PANEL} 0%, {BG} 82%);
          border: 1px solid {BORDER}; border-radius: 10px; overflow: hidden;
          display: flex; flex-direction: column; justify-content: space-between; padding: 10px 14px;
        }}
        .twin-stage-wrap {{
          position: absolute; inset: 0; z-index: 1;
        }}
        .twin-stage {{
          position: relative; width: 100%; height: 100%;
        }}
        .twin-fallback {{
          position: relative; z-index: 2; margin: auto; padding: 8px 14px;
          font-family: {FONT_MONO}; font-size: 12px; color: {PALETTE['text_secondary']};
          background: rgba(18, 24, 33, 0.9); border: 1px solid {BORDER}; border-radius: 6px;
          display: none;
        }}
        .corner {{ position: absolute; width: 12px; height: 12px; border-color: {ACCENT}; opacity: 0.45; z-index: 15; pointer-events: none; }}
        .c-tl {{ top: 7px; left: 7px; border-top: 2px solid; border-left: 2px solid; }}
        .c-tr {{ top: 7px; right: 7px; border-top: 2px solid; border-right: 2px solid; }}
        .c-bl {{ bottom: 7px; left: 7px; border-bottom: 2px solid; border-left: 2px solid; }}
        .c-br {{ bottom: 7px; right: 7px; border-bottom: 2px solid; border-right: 2px solid; }}
        .hud-top {{
          position: relative; z-index: 15; display: flex; justify-content: space-between; align-items: center;
          font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: {PALETTE['text_secondary']};
          pointer-events: none;
        }}
        .hud-chip {{
          font-family: {FONT_MONO}; font-size: 10px; padding: 2px 8px; border-radius: 4px;
          border: 1px solid {accent_hex}55; background: {accent_hex}1A; color: {accent_hex};
        }}
        .hud-bottom {{
          position: relative; z-index: 15; display: flex; justify-content: space-between; align-items: center;
          font-family: {FONT_MONO}; font-size: 11px; color: {PALETTE['text_muted']};
          border-top: 1px solid {BORDER}; padding-top: 6px;
          background: linear-gradient(180deg, transparent 0%, rgba(11, 15, 20, 0.72) 100%);
          pointer-events: none;
        }}
      </style>
    </head>
    <body>
      <div class="twin-frame" id="motorguard-twin-root">
        <div class="twin-stage-wrap"><div id="twin-stage" class="twin-stage"></div></div>
        <div id="twin-fallback" class="twin-fallback"></div>
        <div class="corner c-tl"></div><div class="corner c-tr"></div>
        <div class="corner c-bl"></div><div class="corner c-br"></div>
        <div class="hud-top">
          <span>3D Motor Viewport &middot; EV-PM-1200</span>
          <span class="hud-chip">{html.escape(status)}</span>
        </div>
        <div class="hud-bottom">
          <span>RPM {rpm_txt} &middot; Vib {vib_txt}</span>
          <span>STATE: {fault_label}</span>
        </div>
      </div>
      <script>__THREE_MIN_JS__</script>
      <script>__MOTOR_TWIN_JS__</script>
      <script>
        window.__MOTORGUARD_TWIN_STATE__ = {state_json};
        (function () {{
          var stage = document.getElementById("twin-stage");
          var fallback = document.getElementById("twin-fallback");
          if (!window.THREE || !window.MotorTwin) {{
            if (fallback) {{
              fallback.style.display = "block";
              fallback.textContent = !window.THREE
                ? "Three.js r128 unavailable."
                : "MotorTwin bundle failed to initialize.";
            }}
            return;
          }}
          window.MotorTwin.init(stage);
          window.MotorTwin.update(window.__MOTORGUARD_TWIN_STATE__);
        }})();
      </script>
    </body>
    </html>
    """
    return shell.replace("__THREE_MIN_JS__", three_js).replace("__MOTOR_TWIN_JS__", twin_js)


def render_twin(state: dict) -> None:
    """Render the interactive 3D Digital Twin panel via st.components.v1.html."""
    twin_html = build_twin_html(state)
    components.html(twin_html, height=302, scrolling=False)


def render_risk_panel(summary: dict) -> None:
    """Render right hero column: failure risk %, time-to-failure, fault type + confidence."""
    risk = summary["failure_risk"]
    ttf = html.escape(summary["ttf_text"])
    fault_type = html.escape(summary["fault_type"])
    conf = summary["confidence"]
    col_hex = status_color(summary["status"])

    if risk is None:
        risk_str = "Unscored"
        bar_pct = 0.0
    else:
        risk_str = f"{risk:.1f}%"
        bar_pct = min(risk, 100.0)

    conf_str = f"Confidence: {conf:.0f}%" if risk is not None else "Scoring skipped"

    _render_html(
        f"""
        <div class="mg-risk-block">
            <div class="mg-risk-item">
                <div class="mg-risk-key">Failure Risk</div>
                <div class="mg-risk-val" style="color: {col_hex};">{risk_str}</div>
                <div class="mg-risk-bar-bg">
                    <div style="width: {bar_pct:.1f}%; height: 100%; background: {col_hex}; border-radius: 3px;"></div>
                </div>
            </div>
            <div class="mg-risk-item">
                <div class="mg-risk-key">Operating Outlook</div>
                <div class="mg-risk-val" style="font-size: 1.04rem;">{ttf}</div>
            </div>
            <div class="mg-risk-item">
                <div class="mg-risk-key">Fault Classification &amp; Confidence</div>
                <div style="font-size: 0.90rem; font-weight: 600; color: {PALETTE['text_primary']}; line-height: 1.3;">
                    {fault_type}
                </div>
                <div class="mono" style="font-size: 0.78rem; color: {ACCENT}; margin-top: 0.25rem;">
                    {conf_str}
                </div>
            </div>
        </div>
        """
    )


def _build_sparkline_svg(values: list[float], stroke_color: str) -> str:
    """Build a lightweight responsive SVG sparkline for a KPI card."""
    clean = [v for v in values if v is not None and pd.notna(v)]
    if len(clean) < 2:
        return ""
    vmin = min(clean)
    vmax = max(clean)
    span = vmax - vmin
    w = 180.0
    h = 32.0
    pad = 3.0

    pts = []
    n = len(clean)
    for i, val in enumerate(clean):
        x = (i / max(n - 1, 1)) * w
        if span <= 1e-9:
            y = h / 2.0
        else:
            norm = (val - vmin) / span
            y = (h - pad) - norm * (h - 2 * pad)
        pts.append(f"{x:.1f},{y:.1f}")

    polyline = " ".join(pts)
    area_pts = f"0,{h:.1f} {polyline} {w:.1f},{h:.1f}"

    return (
        f'<svg viewBox="0 0 {w:.0f} {h:.0f}" width="100%" height="32" preserveAspectRatio="none">'
        f'<polygon points="{area_pts}" fill="{stroke_color}" fill-opacity="0.12" />'
        f'<polyline points="{polyline}" fill="none" stroke="{stroke_color}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" />'
        f"</svg>"
    )


def render_kpi_cards(
    results: pd.DataFrame,
    thresholds: dict,
    fields_to_show: list[str] | None = None,
) -> None:
    """Render KPI cards with sparklines, delta vs 1-min avg, and threshold-colored borders."""
    latest = results.iloc[-1]
    fields = fields_to_show or [
        f for f in LIVE_SENSOR_FIELDS if f in results.columns and results[f].notna().any()
    ]
    if not fields:
        fields = list(LIVE_SENSOR_FIELDS)

    cols = st.columns(len(fields))
    window_df = results.tail(60)

    for col, field in zip(cols, fields):
        meta = SENSOR_META[field]
        raw_latest = latest.get(field)
        has_val = raw_latest is not None and pd.notna(raw_latest)

        if not has_val:
            border_hex = WARN
            state_badge = "MISSING"
            val_str = "—"
            delta_line = "No reading in latest frame"
            delta_color = WARN
            spark_svg = _build_sparkline_svg(
                window_df[field].dropna().astype(float).tolist() if field in window_df.columns else [],
                border_hex,
            )
        else:
            latest_val = float(raw_latest)
            series_vals = window_df[field].dropna().astype(float)
            avg_1m = float(series_vals.mean()) if not series_vals.empty else latest_val
            delta = latest_val - avg_1m

            state = _channel_state(field, latest_val, thresholds)
            border_hex = status_color(state)
            state_badge = "OK" if state == "OK" else ("ELEVATED" if state == "WARN" else "BREACH")

            val_str = meta["fmt"].format(latest_val)
            delta_str = meta["delta_fmt"].format(delta)
            arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "•")
            delta_line = f"{arrow} {delta_str} {meta['unit']} vs 1-min avg"
            delta_color = PALETTE["text_secondary"] if state == "OK" else border_hex
            spark_svg = _build_sparkline_svg(series_vals.tolist(), border_hex)

        with col:
            _render_html(
                f"""
                <div class="mg-kpi-card" style="border-color: {border_hex}55; border-top: 3px solid {border_hex};">
                    <div class="mg-kpi-top">
                        <span class="mg-kpi-title">{meta['short_label']}</span>
                        <span class="mg-kpi-state" style="background: {border_hex}1F; color: {border_hex};">{state_badge}</span>
                    </div>
                    <div class="mg-kpi-val-row">
                        <span class="mg-kpi-val">{val_str}</span>
                        <span class="mg-kpi-unit">{meta['unit']}</span>
                    </div>
                    <div class="mg-kpi-delta" style="color: {delta_color};">
                        {delta_line}
                    </div>
                    <div class="mg-kpi-spark">{spark_svg}</div>
                </div>
                """
            )


def render_diagnostics_card(
    latest_row: pd.Series,
    summary: dict,
    contrib_fig,
    explanation_items: list[dict[str, Any]] | None = None,
    key_prefix: str = "default",
) -> None:
    """Render AI Diagnostics card with feature-contribution chart, anomaly explanation, and action."""
    col_left, col_right = st.columns([1.1, 1.0])

    with col_left:
        st.plotly_chart(
            contrib_fig,
            width="stretch",
            config={"displayModeBar": False},
            key=f"{key_prefix}_contrib_chart",
        )

    with col_right:
        status_label = summary["status"]
        col_hex = status_color(status_label)
        reason_text = html.escape(str(latest_row.get("diagnostic_reason", "No diagnostic reason recorded.")))
        action_text = html.escape(str(latest_row.get("recommendation", "Verify sensor configuration.")))
        raw_score = latest_row.get("anomaly_score")
        score_str = (
            f"{float(raw_score):+.4f}"
            if raw_score is not None and pd.notna(raw_score)
            else "N/A (Unscored)"
        )

        is_anomalous = (
            status_label in {"WARNING", "CRITICAL"}
            or bool(latest_row.get("is_anomaly"))
            or str(latest_row.get("diagnostic_status", "")).upper() == "WARNING"
        )

        explain_html = ""
        if is_anomalous and explanation_items:
            rows_html = []
            for item in explanation_items:
                rows_html.append(
                    f"""
                    <div class="mg-explain-row">
                        <span style="color:{PALETTE['text_primary']}; font-weight:600;">{html.escape(item['label'])}</span>
                        <span class="mono" style="color:{PALETTE['text_secondary']};">
                            {html.escape(item['value_str'])} ({html.escape(item['ref_str'])}) &middot;
                            <strong style="color:{col_hex};">z={item['z_score']:.2f}</strong>
                        </span>
                    </div>
                    """
                )
            explain_html = (
                '<div class="mg-explain-list">'
                '<div style="font-size:0.68rem; text-transform:uppercase; letter-spacing:0.08em; '
                f'color:{WARN}; font-weight:700; margin-bottom:0.25rem;">Top Contributing Features</div>'
                + "".join(rows_html)
                + "</div>"
            )

        st.markdown(
            "\n".join(
                line.lstrip()
                for line in f"""
            <div class="mg-diag-box">
                <div class="mg-panel-header">
                    <span class="mg-panel-label">Diagnostic Assessment &amp; Action</span>
                    <span class="mono" style="font-size: 0.74rem; color: {PALETTE['text_secondary']};">
                        IF Score: <strong style="color: {col_hex};">{score_str}</strong>
                    </span>
                </div>
                <div style="font-size: 0.84rem; color: {PALETTE['text_secondary']}; margin-bottom: 0.4rem;">
                    <strong style="color: {PALETTE['text_primary']};">Observation:</strong> {reason_text}
                </div>
                {explain_html}
                <div class="mg-diag-action">
                    <div style="font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.08em; color: {ACCENT}; font-weight: 700; margin-bottom: 0.2rem;">
                        Recommended Action
                    </div>
                    {action_text}
                </div>
            </div>
            """.splitlines()
                if line.strip()
            ),
            unsafe_allow_html=True,
        )


def _format_readable_reading_summary(row: pd.Series) -> str:
    """Build a readable metric summary string without raw column names."""
    parts = []
    for field, lbl, fmt in [
        ("rpm", "Speed", "{:.0f} RPM"),
        ("vibration_rms_g", "Vibration", "{:.3f} g"),
        ("voltage_v", "Voltage", "{:.2f} V"),
        ("current_a", "Current", "{:.2f} A"),
    ]:
        val = row.get(field)
        if val is not None and pd.notna(val):
            parts.append(f"{lbl} {fmt.format(float(val))}")
    return " · ".join(parts) if parts else "No complete channel readings"


def render_alert_feed(results: pd.DataFrame, thresholds: dict) -> None:
    """Render alert feed as a vertical timeline with severity chips and readable labels."""
    latest = results.iloc[-1]
    warnings = results[results["diagnostic_status"] == "WARNING"].tail(12).iloc[::-1]

    if _is_insufficient_row(latest) and warnings.empty:
        latest_ts = format_ist(latest["timestamp"]).strftime("%H:%M:%S IST · %d %b %Y")
        _render_html(
            f"""
            <div class="mg-timeline">
                <div class="mg-tl-item" style="border-left: 3px solid {WARN};">
                    <span class="mg-tl-dot" style="background: {WARN};"></span>
                    <div class="mg-tl-head">
                        <div class="mg-tl-left">
                            <span class="mg-tl-chip" style="background: {WARN}1F; color: {WARN}; border: 1px solid {WARN}55;">INSUFFICIENT SENSORS</span>
                            <span class="mg-tl-time">{latest_ts}</span>
                        </div>
                        <span class="mg-tl-metrics">Window skipped — not scored</span>
                    </div>
                    <div class="mg-tl-msg">
                        Required sensor readings are missing or disconnected. Healthy status is withheld until full sensor coverage resumes.
                    </div>
                </div>
            </div>
            """
        )
        return

    if str(latest.get("diagnostic_status", "")).upper() == "UNSCORED" and warnings.empty:
        latest_ts = format_ist(latest["timestamp"]).strftime("%H:%M:%S IST · %d %b %Y")
        _render_html(
            f"""
            <div class="mg-timeline">
                <div class="mg-tl-item" style="border-left: 3px solid {ACCENT};">
                    <span class="mg-tl-dot" style="background: {ACCENT};"></span>
                    <div class="mg-tl-head">
                        <div class="mg-tl-left">
                            <span class="mg-tl-chip" style="background: {ACCENT}1F; color: {ACCENT}; border: 1px solid {ACCENT}55;">UNSCORED</span>
                            <span class="mg-tl-time">{latest_ts}</span>
                        </div>
                        <span class="mg-tl-metrics">{len(results)} readings in raw view</span>
                    </div>
                    <div class="mg-tl-msg">
                        AI anomaly scoring is disabled in Raw mode; threshold checks recorded zero breaches.
                    </div>
                </div>
            </div>
            """
        )
        return

    if warnings.empty:
        latest_ts = format_ist(latest["timestamp"]).strftime("%H:%M:%S IST · %d %b %Y")
        _render_html(
            f"""
            <div class="mg-timeline">
                <div class="mg-tl-item" style="border-left: 3px solid {OK};">
                    <span class="mg-tl-dot" style="background: {OK};"></span>
                    <div class="mg-tl-head">
                        <div class="mg-tl-left">
                            <span class="mg-tl-chip" style="background: {OK}1F; color: {OK}; border: 1px solid {OK}55;">NOMINAL</span>
                            <span class="mg-tl-time">{latest_ts}</span>
                        </div>
                        <span class="mg-tl-metrics">0 warnings in {len(results)} readings</span>
                    </div>
                    <div class="mg-tl-msg">
                        All active motor telemetry channels are operating within configured thresholds with zero confirmed AI anomalies.
                    </div>
                </div>
            </div>
            """
        )
        return

    items_html = ['<div class="mg-timeline">']
    for _, row in warnings.iterrows():
        breached = [
            f for f in LIVE_SENSOR_FIELDS
            if f in row.index and pd.notna(row[f]) and _channel_state(f, float(row[f]), thresholds) == "CRIT"
        ]
        confirmed_ai = bool(row.get("confirmed_anomaly", False))

        if len(breached) >= 2 or (breached and confirmed_ai):
            sev_label = "CRITICAL"
            sev_color = CRIT
        else:
            sev_label = "WARNING"
            sev_color = WARN

        channel_tags = (
            ", ".join(SENSOR_META[f]["short_label"] for f in breached)
            if breached
            else "Multivariate AI Pattern"
        )

        ts_str = format_ist(row["timestamp"]).strftime("%H:%M:%S IST · %d %b %Y")
        metrics_str = html.escape(_format_readable_reading_summary(row))
        reason_str = html.escape(str(row["diagnostic_reason"]))

        items_html.append(
            f"""
            <div class="mg-tl-item" style="border-left: 3px solid {sev_color};">
                <span class="mg-tl-dot" style="background: {sev_color};"></span>
                <div class="mg-tl-head">
                    <div class="mg-tl-left">
                        <span class="mg-tl-chip" style="background: {sev_color}1F; color: {sev_color}; border: 1px solid {sev_color}55;">{sev_label}</span>
                        <span class="mg-tl-chip" style="background: {BG}; color: {PALETTE['text_secondary']}; border: 1px solid {BORDER};">{html.escape(channel_tags)}</span>
                        <span class="mg-tl-time">{ts_str}</span>
                    </div>
                    <span class="mg-tl-metrics">{metrics_str}</span>
                </div>
                <div class="mg-tl-msg">{reason_str}</div>
            </div>
            """
        )
    items_html.append("</div>")
    _render_html("\n".join(items_html))


def render_raw_data_expander(results: pd.DataFrame, key_prefix: str = "default") -> None:
    """Render collapsed raw dataset expander with IST timestamps and CSV download."""
    with st.expander("Raw Telemetry & Diagnostic Dataset", expanded=False):
        display_df = results.copy()
        ist_series = pd.to_datetime(display_df["timestamp"], errors="coerce")
        if ist_series.dt.tz is None:
            ist_series = ist_series.dt.tz_localize("UTC")
        display_df["timestamp"] = ist_series.dt.tz_convert("Asia/Kolkata").dt.strftime(
            "%Y-%m-%d %H:%M:%S IST"
        )

        cols_to_show = [
            "timestamp",
            "rpm",
            "vibration_rms_g",
            "voltage_v",
            "current_a",
            "power_w",
            "anomaly_score",
            "ai_status",
            "diagnostic_status",
            "diagnostic_reason",
        ]
        cols_present = [c for c in cols_to_show if c in display_df.columns]
        renamed = {
            "timestamp": "Timestamp (IST)",
            "rpm": "Motor Speed (RPM)",
            "vibration_rms_g": "Vibration (g)",
            "voltage_v": "Voltage (V)",
            "current_a": "Current (A)",
            "power_w": "Power (W)",
            "anomaly_score": "Anomaly Score",
            "ai_status": "AI Status",
            "diagnostic_status": "Diagnostic Status",
            "diagnostic_reason": "Diagnostic Finding",
        }
        view_df = display_df[cols_present].rename(columns=renamed)

        st.dataframe(view_df, width="stretch", hide_index=True)

        csv_bytes = view_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Telemetry CSV",
            data=csv_bytes,
            file_name=f"motorguard_{key_prefix}_ist.csv",
            mime="text/csv",
            key=f"{key_prefix}_download_csv",
        )


def get_data_provenance_text(
    use_live_model: bool,
    score_with_ai: bool = True,
    live_db_path: str | Path = LIVE_DB_PATH,
    healthy_csv_path: str | Path = HEALTHY_DATA_FILE,
) -> str:
    """
    Return an honest, verifiable data provenance statement for the active model
    without guessing unrecorded training history.
    """
    if not score_with_ai:
        return "Raw telemetry view — no Isolation Forest model active for scoring."

    db_path = Path(live_db_path)
    real_sessions = 0
    if db_path.exists():
        try:
            conn = sqlite3.connect(str(db_path), timeout=2.0)
            try:
                real_sessions = int(conn.execute("SELECT COUNT(*) FROM sessions;").fetchone()[0])
            finally:
                conn.close()
        except Exception:
            real_sessions = 0

    synth_rows = 0
    csv_path = Path(healthy_csv_path)
    if csv_path.exists():
        try:
            synth_rows = len(pd.read_csv(csv_path))
        except Exception:
            synth_rows = 0

    if use_live_model:
        if not MODEL_V2_FILE.exists():
            return "Isolation Forest v2 — model artifact not found; provenance not recorded."
        if real_sessions == 0:
            return (
                f"Isolation Forest v2 (12-feature live schema) — trained on synthetic healthy data only "
                f"({synth_rows} rows in data/healthy_data.csv; 0 live DB sessions recorded), "
                "not yet validated on physical hardware."
            )
        return (
            f"Isolation Forest v2 — active artifact on disk ({MODEL_V2_FILE.name}); "
            f"{real_sessions} live DB session(s) present, exact post-retrain real-vs-synthetic split "
            "is not persisted in a model metadata file."
        )

    if not MODEL_FILE.exists():
        return "Isolation Forest v1 — model artifact not found; provenance not recorded."
    return (
        f"Isolation Forest v1 (15-feature legacy prototype) — trained on synthetic healthy data only "
        f"({synth_rows} rows in data/healthy_data.csv), not validated on physical hardware."
    )


def render_provenance_footer(provenance_text: str) -> None:
    """Render the persistent data provenance footer."""
    _render_html(
        f"""
        <div class="mg-provenance-footer">
            <span><strong>Data Provenance:</strong> {html.escape(provenance_text)}</span>
            <span class="mono" style="color:{PALETTE['text_muted']};">MotorGuard AI · SustainIQ</span>
        </div>
        """
    )
