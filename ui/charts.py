"""Plotly visualizations for MotorGuard AI using the dark industrial theme."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import HEALTHY_BASELINE, LIVE_SENSOR_FIELDS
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
    PLOTLY_TEMPLATE_NAME,
    SENSOR_META,
    WARN,
    status_color,
)


def _to_ist_wall_time(series: pd.Series) -> pd.Series:
    """Convert timestamp series to wall-clock Asia/Kolkata naive datetimes for Plotly."""
    ts = pd.to_datetime(series, errors="coerce")
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("UTC")
    return ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)


def build_health_gauge(health_score: float, status: str) -> go.Figure:
    """Build the 0-100 Motor Health Score gauge."""
    score = float(np.clip(health_score, 0.0, 100.0))
    accent_color = status_color(status)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={
                "font": {
                    "family": FONT_MONO,
                    "size": 36,
                    "color": PALETTE["text_primary"],
                },
                "valueformat": ".0f",
                "suffix": "",
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": BORDER,
                    "tickvals": [0, 25, 50, 75, 100],
                    "tickfont": {
                        "family": FONT_MONO,
                        "size": 10,
                        "color": PALETTE["text_muted"],
                    },
                },
                "bar": {"color": accent_color, "thickness": 0.28},
                "bgcolor": BG,
                "borderwidth": 1,
                "bordercolor": BORDER,
                "steps": [
                    {"range": [0, 45], "color": "rgba(239, 68, 68, 0.16)"},
                    {"range": [45, 75], "color": "rgba(245, 158, 11, 0.15)"},
                    {"range": [75, 100], "color": "rgba(16, 185, 129, 0.14)"},
                ],
                "threshold": {
                    "line": {"color": PALETTE["text_secondary"], "width": 2},
                    "thickness": 0.75,
                    "value": 75,
                },
            },
        )
    )

    fig.update_layout(
        template=PLOTLY_TEMPLATE_NAME,
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        height=215,
        margin=dict(l=18, r=18, t=18, b=8),
    )
    return fig


def _compute_threshold_utilization(
    series: pd.Series,
    metric: str,
    thresholds: dict,
) -> pd.Series:
    """Express a sensor reading as percentage of its warning limit (100% = limit)."""
    if metric == "rpm":
        rpm_min = max(float(thresholds["rpm_min"]), 1.0)
        return (rpm_min / series.clip(lower=1.0)) * 100.0
    if metric == "vibration_rms_g":
        vmax = max(float(thresholds["vibration_max_g"]), 1e-6)
        return (series / vmax) * 100.0
    if metric == "current_a":
        imax = max(float(thresholds["current_max_a"]), 1e-6)
        return (series / imax) * 100.0
    if metric == "voltage_v":
        vmin = float(thresholds["voltage_min_v"])
        vmax = float(thresholds["voltage_max_v"])
        vmid = (vmin + vmax) / 2.0
        half_span = max((vmax - vmin) / 2.0, 1e-6)
        return (np.abs(series - vmid) / half_span) * 100.0
    return series


def _add_single_metric_bands(
    fig: go.Figure,
    metric: str,
    values: pd.Series,
    thresholds: dict,
) -> None:
    """Add shaded threshold bands and limit lines for a single-metric telemetry view."""
    finite_vals = pd.to_numeric(values, errors="coerce").dropna()
    y_min = float(finite_vals.min()) if not finite_vals.empty else 0.0
    y_max = float(finite_vals.max()) if not finite_vals.empty else 1.0

    if metric == "rpm":
        rpm_min = float(thresholds["rpm_min"])
        caution_top = rpm_min * 1.12
        fig.add_hrect(
            y0=0,
            y1=rpm_min,
            fillcolor="rgba(239, 68, 68, 0.11)",
            line_width=0,
            row=1,
            col=1,
        )
        fig.add_hrect(
            y0=rpm_min,
            y1=caution_top,
            fillcolor="rgba(245, 158, 11, 0.08)",
            line_width=0,
            row=1,
            col=1,
        )
        fig.add_hline(
            y=rpm_min,
            line_dash="dash",
            line_color=CRIT,
            line_width=1.3,
            annotation_text=f"Min Limit ({rpm_min:.0f} RPM)",
            annotation_position="bottom right",
            annotation_font=dict(family=FONT_MONO, size=10, color=CRIT),
            row=1,
            col=1,
        )
    elif metric == "voltage_v":
        vmin = float(thresholds["voltage_min_v"])
        vmax = float(thresholds["voltage_max_v"])
        pad = max((vmax - vmin) * 0.25, 1.0)
        low_edge = min(y_min - 0.5, vmin - pad)
        high_edge = max(y_max + 0.5, vmax + pad)
        fig.add_hrect(
            y0=low_edge,
            y1=vmin,
            fillcolor="rgba(239, 68, 68, 0.11)",
            line_width=0,
            row=1,
            col=1,
        )
        fig.add_hrect(
            y0=vmax,
            y1=high_edge,
            fillcolor="rgba(239, 68, 68, 0.11)",
            line_width=0,
            row=1,
            col=1,
        )
        fig.add_hline(
            y=vmin,
            line_dash="dash",
            line_color=CRIT,
            line_width=1.2,
            annotation_text=f"Min ({vmin:.1f} V)",
            annotation_position="bottom right",
            annotation_font=dict(family=FONT_MONO, size=10, color=CRIT),
            row=1,
            col=1,
        )
        fig.add_hline(
            y=vmax,
            line_dash="dash",
            line_color=CRIT,
            line_width=1.2,
            annotation_text=f"Max ({vmax:.1f} V)",
            annotation_position="top right",
            annotation_font=dict(family=FONT_MONO, size=10, color=CRIT),
            row=1,
            col=1,
        )
    else:
        limit_map = {
            "vibration_rms_g": float(thresholds["vibration_max_g"]),
            "current_a": float(thresholds["current_max_a"]),
        }
        limit = limit_map[metric]
        unit = SENSOR_META[metric]["unit"]
        caution_start = limit * 0.85
        top_edge = max(y_max * 1.12, limit * 1.2)

        fig.add_hrect(
            y0=caution_start,
            y1=limit,
            fillcolor="rgba(245, 158, 11, 0.08)",
            line_width=0,
            row=1,
            col=1,
        )
        fig.add_hrect(
            y0=limit,
            y1=top_edge,
            fillcolor="rgba(239, 68, 68, 0.12)",
            line_width=0,
            row=1,
            col=1,
        )
        fig.add_hline(
            y=limit,
            line_dash="dash",
            line_color=CRIT,
            line_width=1.3,
            annotation_text=f"Max Limit ({limit:g} {unit})",
            annotation_position="top right",
            annotation_font=dict(family=FONT_MONO, size=10, color=CRIT),
            row=1,
            col=1,
        )


def build_telemetry_chart(
    results: pd.DataFrame,
    selected_metrics: list[str],
    thresholds: dict,
) -> go.Figure:
    """
    Build the combined Telemetry + Anomaly Score Plotly figure.

    Top subplot: selected sensor channels with threshold bands and red anomaly markers.
    Bottom subplot: Isolation Forest anomaly score over IST time.
    """
    times_ist = _to_ist_wall_time(results["timestamp"])
    warning_mask = results["diagnostic_status"] == "WARNING"
    confirmed_ai_mask = (
        results["confirmed_anomaly"]
        if "confirmed_anomaly" in results.columns
        else warning_mask
    )

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.70, 0.30],
        vertical_spacing=0.07,
        subplot_titles=("Sensor Telemetry (IST)", "Isolation Forest Anomaly Score"),
    )

    if not selected_metrics:
        fig.add_annotation(
            text="Select at least one telemetry channel above to inspect trends.",
            xref="x domain",
            yref="y domain",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(family=FONT_SANS, size=13, color=PALETTE["text_secondary"]),
            row=1,
            col=1,
        )
    elif len(selected_metrics) == 1:
        metric = selected_metrics[0]
        meta = SENSOR_META[metric]
        values = results[metric]

        _add_single_metric_bands(fig, metric, values, thresholds)

        fig.add_trace(
            go.Scatter(
                x=times_ist,
                y=values,
                mode="lines",
                name=f"{meta['label']} ({meta['unit']})",
                line=dict(color=meta["color"], width=2),
                hovertemplate=(
                    f"<b>{meta['label']}</b><br>"
                    "IST: %{x|%H:%M:%S}<br>"
                    f"Value: %{{y:.3f}} {meta['unit']}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

        if warning_mask.any():
            fig.add_trace(
                go.Scatter(
                    x=times_ist[warning_mask],
                    y=values[warning_mask],
                    mode="markers",
                    name="Anomaly / Breach",
                    marker=dict(
                        color=CRIT,
                        size=7,
                        symbol="circle",
                        line=dict(color="#0B0F14", width=1),
                    ),
                    hovertemplate=(
                        f"<b>WARNING — {meta['label']}</b><br>"
                        "IST: %{x|%H:%M:%S}<br>"
                        f"Value: %{{y:.3f}} {meta['unit']}<extra></extra>"
                    ),
                ),
                row=1,
                col=1,
            )

        fig.update_yaxes(title_text=f"{meta['short_label']} ({meta['unit']})", row=1, col=1)
    else:
        # Multi-metric normalized utilization view (% of configured threshold)
        max_pct = 115.0
        anomaly_x: list = []
        anomaly_y: list[float] = []

        for metric in selected_metrics:
            meta = SENSOR_META[metric]
            raw_vals = pd.to_numeric(results[metric], errors="coerce")
            util_vals = _compute_threshold_utilization(raw_vals, metric, thresholds)
            finite_util = util_vals.dropna()
            if not finite_util.empty:
                max_pct = max(max_pct, float(finite_util.max()) * 1.08)

            fig.add_trace(
                go.Scatter(
                    x=times_ist,
                    y=util_vals,
                    mode="lines",
                    name=f"{meta['short_label']} ({meta['unit']})",
                    line=dict(color=meta["color"], width=2),
                    customdata=raw_vals,
                    hovertemplate=(
                        f"<b>{meta['label']}</b><br>"
                        "IST: %{x|%H:%M:%S}<br>"
                        f"Actual: %{{customdata:.3f}} {meta['unit']}<br>"
                        "Limit Load: %{y:.1f}%<extra></extra>"
                    ),
                ),
                row=1,
                col=1,
            )

            if warning_mask.any():
                anomaly_x.extend(times_ist[warning_mask].tolist())
                anomaly_y.extend(util_vals[warning_mask].tolist())

        fig.add_hrect(
            y0=85,
            y1=100,
            fillcolor="rgba(245, 158, 11, 0.08)",
            line_width=0,
            row=1,
            col=1,
        )
        fig.add_hrect(
            y0=100,
            y1=max_pct,
            fillcolor="rgba(239, 68, 68, 0.11)",
            line_width=0,
            row=1,
            col=1,
        )
        fig.add_hline(
            y=100,
            line_dash="dash",
            line_color=CRIT,
            line_width=1.3,
            annotation_text="100% Threshold Limit",
            annotation_position="top right",
            annotation_font=dict(family=FONT_MONO, size=10, color=CRIT),
            row=1,
            col=1,
        )

        if anomaly_x:
            fig.add_trace(
                go.Scatter(
                    x=anomaly_x,
                    y=anomaly_y,
                    mode="markers",
                    name="Anomaly / Breach",
                    marker=dict(
                        color=CRIT,
                        size=6,
                        line=dict(color="#0B0F14", width=1),
                    ),
                    hoverinfo="skip",
                ),
                row=1,
                col=1,
            )

        fig.update_yaxes(title_text="Threshold Load (%)", row=1, col=1)

    # Bottom subplot: Isolation Forest anomaly score
    if "anomaly_score" in results.columns and results["anomaly_score"].notna().any():
        scores = pd.to_numeric(results["anomaly_score"], errors="coerce")
        fig.add_trace(
            go.Scatter(
                x=times_ist,
                y=scores,
                mode="lines",
                name="Anomaly Score",
                line=dict(color=ACCENT, width=1.8),
                fill="tozeroy",
                fillcolor="rgba(34, 211, 238, 0.09)",
                hovertemplate=(
                    "<b>Anomaly Score</b><br>"
                    "IST: %{x|%H:%M:%S}<br>"
                    "Score: %{y:.4f}<extra></extra>"
                ),
            ),
            row=2,
            col=1,
        )

        fig.add_hline(
            y=0.0,
            line_dash="dot",
            line_color=WARN,
            line_width=1.2,
            annotation_text="IF Boundary (0.0)",
            annotation_position="top right",
            annotation_font=dict(family=FONT_MONO, size=10, color=WARN),
            row=2,
            col=1,
        )

        if confirmed_ai_mask.any():
            fig.add_trace(
                go.Scatter(
                    x=times_ist[confirmed_ai_mask],
                    y=scores[confirmed_ai_mask],
                    mode="markers",
                    name="Confirmed AI Flag (3+ consec)",
                    marker=dict(
                        color=CRIT,
                        size=7,
                        symbol="diamond",
                        line=dict(color="#0B0F14", width=1),
                    ),
                    hovertemplate=(
                        "<b>Confirmed AI Anomaly</b><br>"
                        "IST: %{x|%H:%M:%S}<br>"
                        "Score: %{y:.4f}<extra></extra>"
                    ),
                ),
                row=2,
                col=1,
            )
    else:
        fig.add_annotation(
            text="Anomaly score unavailable (raw unscored or insufficient sensor data).",
            xref="x2 domain",
            yref="y2 domain",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(family=FONT_SANS, size=11, color=PALETTE["text_muted"]),
            row=2,
            col=1,
        )

    fig.update_yaxes(title_text="Score", row=2, col=1)
    fig.update_xaxes(title_text="Time (Asia/Kolkata IST)", tickformat="%H:%M:%S", row=2, col=1)

    fig.update_layout(
        template=PLOTLY_TEMPLATE_NAME,
        height=500,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0.0,
        ),
        margin=dict(l=54, r=20, t=54, b=42),
    )

    # Style subplot titles
    for ann in fig.layout.annotations:
        if ann.text in ("Sensor Telemetry (IST)", "Isolation Forest Anomaly Score"):
            ann.font = dict(family=FONT_SANS, size=12, color=PALETTE["text_secondary"])

    return fig


def build_feature_contribution_chart(
    latest_row: pd.Series,
    thresholds: dict,
    available_fields: list[str] | None = None,
) -> go.Figure:
    """
    Build a horizontal bar chart showing each channel's relative contribution
    to deviation from nominal operating baseline.
    """
    candidate_fields = available_fields or list(LIVE_SENSOR_FIELDS)
    fields = [
        f for f in candidate_fields if f in latest_row.index and pd.notna(latest_row[f])
    ]
    if not fields:
        fig = go.Figure()
        fig.add_annotation(
            text="No valid sensor channels available for attribution.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(family=FONT_SANS, size=12, color=PALETTE["text_muted"]),
        )
        fig.update_layout(template=PLOTLY_TEMPLATE_NAME, height=230)
        return fig

    nominal_spans = {
        "rpm": max(abs(HEALTHY_BASELINE["rpm"] - float(thresholds["rpm_min"])), 1.0),
        "vibration_rms_g": max(
            abs(float(thresholds["vibration_max_g"]) - HEALTHY_BASELINE["vibration_rms_g"]), 1e-4
        ),
        "voltage_v": max(
            (float(thresholds["voltage_max_v"]) - float(thresholds["voltage_min_v"])) / 2.0, 0.2
        ),
        "current_a": max(
            abs(float(thresholds["current_max_a"]) - HEALTHY_BASELINE["current_a"]), 0.1
        ),
    }

    raw_ratios = {}
    for field in fields:
        val = float(latest_row[field])
        base = float(HEALTHY_BASELINE[field])
        raw_ratios[field] = abs(val - base) / nominal_spans[field]

    total = sum(raw_ratios.values())
    if total <= 1e-9:
        equal_pct = 100.0 / len(fields)
        pct_map = {field: equal_pct for field in fields}
    else:
        pct_map = {field: (raw_ratios[field] / total) * 100.0 for field in fields}

    rows = []
    for field in fields:
        ratio = raw_ratios[field]
        if ratio >= 1.0:
            bar_color = CRIT
        elif ratio >= 0.6:
            bar_color = WARN
        else:
            bar_color = ACCENT
        rows.append(
            {
                "label": SENSOR_META[field]["label"],
                "pct": pct_map[field],
                "ratio": ratio,
                "color": bar_color,
            }
        )

    df_plot = pd.DataFrame(rows).sort_values("pct", ascending=True)

    fig = go.Figure(
        go.Bar(
            x=df_plot["pct"],
            y=df_plot["label"],
            orientation="h",
            marker=dict(
                color=df_plot["color"],
                line=dict(color=BORDER, width=1),
            ),
            text=[f"{v:.1f}%" for v in df_plot["pct"]],
            textposition="outside",
            textfont=dict(family=FONT_MONO, size=11, color=PALETTE["text_primary"]),
            hovertemplate="<b>%{y}</b><br>Contribution: %{x:.1f}%<extra></extra>",
        )
    )

    fig.update_layout(
        template=PLOTLY_TEMPLATE_NAME,
        height=230,
        margin=dict(l=12, r=42, t=26, b=18),
        title=dict(text="Feature Deviation Contribution", font=dict(size=12, color=PALETTE["text_secondary"])),
        xaxis=dict(
            range=[0, max(105.0, float(df_plot["pct"].max()) * 1.18)],
            ticksuffix="%",
            showgrid=True,
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(family=FONT_SANS, size=11, color=PALETTE["text_primary"]),
        ),
    )
    return fig
