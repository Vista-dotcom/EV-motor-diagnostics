"""Dark industrial theme tokens, CSS injection, and Plotly template for MotorGuard AI."""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ==========================================
# COLOR PALETTE & TYPOGRAPHY
# ==========================================

PALETTE = {
    "bg": "#0B0F14",
    "panel": "#121821",
    "panel_alt": "#161E29",
    "border": "#1E2733",
    "border_subtle": "#18202B",
    "accent": "#22D3EE",
    "ok": "#10B981",
    "warn": "#F59E0B",
    "crit": "#EF4444",
    "text_primary": "#E6EDF3",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
}

BG = PALETTE["bg"]
PANEL = PALETTE["panel"]
BORDER = PALETTE["border"]
ACCENT = PALETTE["accent"]
OK = PALETTE["ok"]
WARN = PALETTE["warn"]
CRIT = PALETTE["crit"]

FONT_SANS = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"

PLOTLY_TEMPLATE_NAME = "motorguard_dark"

# Human-readable metadata for every sensor channel
SENSOR_META = {
    "rpm": {
        "label": "Motor Speed",
        "short_label": "RPM",
        "unit": "RPM",
        "fmt": "{:.0f}",
        "delta_fmt": "{:+.0f}",
        "color": "#22D3EE",
    },
    "vibration_rms_g": {
        "label": "Vibration RMS",
        "short_label": "Vibration",
        "unit": "g",
        "fmt": "{:.3f}",
        "delta_fmt": "{:+.3f}",
        "color": "#A78BFA",
    },
    "voltage_v": {
        "label": "Supply Voltage",
        "short_label": "Voltage",
        "unit": "V",
        "fmt": "{:.2f}",
        "delta_fmt": "{:+.2f}",
        "color": "#38BDF8",
    },
    "current_a": {
        "label": "Phase Current",
        "short_label": "Current",
        "unit": "A",
        "fmt": "{:.2f}",
        "delta_fmt": "{:+.2f}",
        "color": "#10B981",
    },
}


def status_color(status: str) -> str:
    """Return the semantic hex color for a status string (never green on insufficient/unscored)."""
    upper = (status or "").upper().replace("_", " ")
    if upper in {"CRITICAL", "CRIT", "FAULT", "DISCONNECTED"}:
        return CRIT
    if upper in {"WARNING", "WARN", "ELEVATED", "INSUFFICIENT SENSORS"}:
        return WARN
    if upper in {"UNSCORED", "RAW", "SIMULATED"}:
        return ACCENT
    return OK


def register_plotly_template() -> str:
    """Register and activate the dark industrial Plotly template."""
    template = go.layout.Template(
        layout=go.Layout(
            paper_bgcolor=PANEL,
            plot_bgcolor=BG,
            font=dict(
                family=FONT_SANS,
                color=PALETTE["text_primary"],
                size=12,
            ),
            title=dict(
                font=dict(
                    family=FONT_SANS,
                    color=PALETTE["text_primary"],
                    size=14,
                ),
                x=0.01,
                xanchor="left",
            ),
            colorway=[
                ACCENT,
                "#A78BFA",
                WARN,
                "#38BDF8",
                OK,
                CRIT,
            ],
            xaxis=dict(
                gridcolor=BORDER,
                linecolor=BORDER,
                zerolinecolor=BORDER,
                tickfont=dict(family=FONT_MONO, size=11, color=PALETTE["text_secondary"]),
                title_font=dict(family=FONT_SANS, size=11, color=PALETTE["text_secondary"]),
                showspikes=True,
                spikecolor=ACCENT,
                spikethickness=1,
                spikedash="dot",
            ),
            yaxis=dict(
                gridcolor=BORDER,
                linecolor=BORDER,
                zerolinecolor=BORDER,
                tickfont=dict(family=FONT_MONO, size=11, color=PALETTE["text_secondary"]),
                title_font=dict(family=FONT_SANS, size=11, color=PALETTE["text_secondary"]),
            ),
            legend=dict(
                bgcolor="rgba(18, 24, 33, 0.85)",
                bordercolor=BORDER,
                borderwidth=1,
                font=dict(family=FONT_SANS, size=11, color=PALETTE["text_secondary"]),
            ),
            hoverlabel=dict(
                bgcolor=PALETTE["panel_alt"],
                bordercolor=BORDER,
                font=dict(family=FONT_MONO, size=11, color=PALETTE["text_primary"]),
            ),
            margin=dict(l=48, r=20, t=38, b=36),
        )
    )
    pio.templates[PLOTLY_TEMPLATE_NAME] = template
    pio.templates.default = PLOTLY_TEMPLATE_NAME
    return PLOTLY_TEMPLATE_NAME


def _clean_html(markup: str) -> str:
    """Strip leading indentation and blank lines so CommonMark renders HTML blocks cleanly."""
    return "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())


def inject_custom_css() -> None:
    """Inject Inter & JetBrains Mono fonts, dark industrial UI styling, and chrome hiding."""
    st.markdown(
        _clean_html(
            f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        :root {{
            --mg-bg: {BG};
            --mg-panel: {PANEL};
            --mg-panel-alt: {PALETTE["panel_alt"]};
            --mg-border: {BORDER};
            --mg-accent: {ACCENT};
            --mg-ok: {OK};
            --mg-warn: {WARN};
            --mg-crit: {CRIT};
            --mg-text: {PALETTE["text_primary"]};
            --mg-text-sec: {PALETTE["text_secondary"]};
            --mg-text-muted: {PALETTE["text_muted"]};
        }}

        html, body, [data-testid="stAppViewContainer"], .stApp {{
            background-color: var(--mg-bg) !important;
            color: var(--mg-text) !important;
            font-family: {FONT_SANS} !important;
        }}

        /* Hide Streamlit chrome (header bar, toolbar, deploy button, menu, footer) */
        #MainMenu {{ visibility: hidden !important; display: none !important; }}
        footer {{ visibility: hidden !important; display: none !important; }}
        [data-testid="stToolbar"] {{ visibility: hidden !important; display: none !important; }}
        [data-testid="stToolbarActions"] {{ visibility: hidden !important; display: none !important; }}
        [data-testid="stDeployButton"] {{ visibility: hidden !important; display: none !important; }}
        [data-testid="stAppDeployButton"] {{ visibility: hidden !important; display: none !important; }}
        [data-testid="stDecoration"] {{ visibility: hidden !important; display: none !important; }}
        [data-testid="stStatusWidget"] {{ visibility: hidden !important; display: none !important; }}
        header[data-testid="stHeader"] {{
            background: transparent !important;
            height: 0px !important;
            min-height: 0px !important;
        }}

        /* Main block spacing */
        .block-container {{
            padding-top: 1.1rem !important;
            padding-bottom: 2.0rem !important;
            padding-left: 1.75rem !important;
            padding-right: 1.75rem !important;
            max-width: 1600px !important;
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: var(--mg-panel) !important;
            border-right: 1px solid var(--mg-border) !important;
        }}
        section[data-testid="stSidebar"] * {{
            font-family: {FONT_SANS};
        }}
        section[data-testid="stSidebar"] .stMarkdown h2,
        section[data-testid="stSidebar"] .stMarkdown h3 {{
            font-size: 0.78rem !important;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--mg-text-sec) !important;
            margin-top: 0.4rem;
        }}

        /* Monospace numeric utility */
        .mono {{
            font-family: {FONT_MONO} !important;
            font-variant-numeric: tabular-nums;
        }}

        /* Section headers */
        .mg-section-title {{
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--mg-text-sec);
            margin: 0.35rem 0 0.55rem 0;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}
        .mg-section-title::before {{
            content: "";
            display: inline-block;
            width: 3px;
            height: 12px;
            background: var(--mg-accent);
            border-radius: 2px;
        }}

        /* Top bar */
        .mg-topbar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 1rem;
            background: linear-gradient(180deg, #141B25 0%, {PANEL} 100%);
            border: 1px solid var(--mg-border);
            border-radius: 10px;
            padding: 0.75rem 1.15rem;
            margin-bottom: 1rem;
        }}
        .mg-brand {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }}
        .mg-brand-title {{
            font-size: 1.05rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            color: var(--mg-text);
            line-height: 1.15;
        }}
        .mg-brand-sub {{
            font-size: 0.72rem;
            color: var(--mg-text-sec);
            letter-spacing: 0.02em;
        }}
        .mg-topbar-right {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
            flex-wrap: wrap;
        }}
        .mg-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            padding: 0.28rem 0.65rem;
            border-radius: 999px;
            font-size: 0.70rem;
            font-weight: 600;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            border: 1px solid var(--mg-border);
            background: var(--mg-bg);
        }}
        .mg-dot {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            display: inline-block;
        }}
        .mg-clock-box {{
            display: flex;
            flex-direction: column;
            align-items: flex-end;
            padding-left: 0.65rem;
            border-left: 1px solid var(--mg-border);
        }}
        .mg-clock-main {{
            font-family: {FONT_MONO};
            font-size: 0.84rem;
            font-weight: 600;
            color: var(--mg-text);
            font-variant-numeric: tabular-nums;
        }}
        .mg-clock-sub {{
            font-family: {FONT_MONO};
            font-size: 0.68rem;
            color: var(--mg-text-muted);
            font-variant-numeric: tabular-nums;
        }}

        /* Generic industrial panel */
        .mg-panel {{
            background: var(--mg-panel);
            border: 1px solid var(--mg-border);
            border-radius: 10px;
            padding: 0.9rem 1rem;
        }}
        .mg-panel-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.55rem;
        }}
        .mg-panel-label {{
            font-size: 0.70rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: var(--mg-text-sec);
        }}
        .mg-status-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.2rem 0.55rem;
            border-radius: 6px;
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }}

        /* Hero risk panel rows */
        .mg-risk-block {{
            background: var(--mg-panel);
            border: 1px solid var(--mg-border);
            border-radius: 10px;
            padding: 0.95rem 1.05rem;
            height: 300px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }}
        .mg-risk-item {{
            padding: 0.45rem 0;
            border-bottom: 1px solid var(--mg-border);
        }}
        .mg-risk-item:last-child {{
            border-bottom: none;
            padding-bottom: 0;
        }}
        .mg-risk-key {{
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--mg-text-sec);
            margin-bottom: 0.2rem;
        }}
        .mg-risk-val {{
            font-family: {FONT_MONO};
            font-size: 1.35rem;
            font-weight: 700;
            color: var(--mg-text);
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }}
        .mg-risk-bar-bg {{
            width: 100%;
            height: 5px;
            background: var(--mg-bg);
            border-radius: 3px;
            overflow: hidden;
            margin-top: 0.35rem;
        }}

        /* KPI cards */
        .mg-kpi-card {{
            background: var(--mg-panel);
            border: 1px solid var(--mg-border);
            border-top-width: 2px;
            border-radius: 10px;
            padding: 0.78rem 0.9rem 0.65rem 0.9rem;
            display: flex;
            flex-direction: column;
            gap: 0.32rem;
        }}
        .mg-kpi-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
        }}
        .mg-kpi-title {{
            font-size: 0.70rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--mg-text-sec);
        }}
        .mg-kpi-state {{
            font-family: {FONT_MONO};
            font-size: 0.64rem;
            font-weight: 600;
            padding: 0.1rem 0.4rem;
            border-radius: 4px;
            text-transform: uppercase;
        }}
        .mg-kpi-val-row {{
            display: flex;
            align-items: baseline;
            gap: 0.35rem;
        }}
        .mg-kpi-val {{
            font-family: {FONT_MONO};
            font-size: 1.48rem;
            font-weight: 700;
            color: var(--mg-text);
            line-height: 1.1;
            font-variant-numeric: tabular-nums;
        }}
        .mg-kpi-unit {{
            font-family: {FONT_MONO};
            font-size: 0.74rem;
            color: var(--mg-text-muted);
        }}
        .mg-kpi-delta {{
            font-family: {FONT_MONO};
            font-size: 0.71rem;
            font-variant-numeric: tabular-nums;
        }}
        .mg-kpi-spark {{
            margin-top: 0.2rem;
            line-height: 0;
        }}

        /* Diagnostics action box */
        .mg-diag-box {{
            background: var(--mg-panel);
            border: 1px solid var(--mg-border);
            border-radius: 10px;
            padding: 1rem 1.1rem;
            height: 100%;
        }}
        .mg-diag-action {{
            background: rgba(34, 211, 238, 0.06);
            border: 1px solid rgba(34, 211, 238, 0.28);
            border-left: 3px solid var(--mg-accent);
            border-radius: 6px;
            padding: 0.7rem 0.85rem;
            margin-top: 0.6rem;
            font-size: 0.84rem;
            color: var(--mg-text);
            line-height: 1.45;
        }}

        /* Vertical Alert Timeline */
        .mg-timeline {{
            position: relative;
            padding-left: 1.35rem;
            margin-top: 0.35rem;
        }}
        .mg-timeline::before {{
            content: "";
            position: absolute;
            left: 5px;
            top: 6px;
            bottom: 6px;
            width: 2px;
            background: var(--mg-border);
        }}
        .mg-tl-item {{
            position: relative;
            background: var(--mg-panel);
            border: 1px solid var(--mg-border);
            border-radius: 8px;
            padding: 0.65rem 0.9rem;
            margin-bottom: 0.55rem;
        }}
        .mg-tl-dot {{
            position: absolute;
            left: -1.35rem;
            top: 0.85rem;
            width: 12px;
            height: 12px;
            border-radius: 50%;
            border: 2px solid var(--mg-bg);
        }}
        .mg-tl-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            flex-wrap: wrap;
            margin-bottom: 0.28rem;
        }}
        .mg-tl-left {{
            display: flex;
            align-items: center;
            gap: 0.55rem;
            flex-wrap: wrap;
        }}
        .mg-tl-chip {{
            font-family: {FONT_MONO};
            font-size: 0.64rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            padding: 0.14rem 0.48rem;
            border-radius: 4px;
            text-transform: uppercase;
        }}
        .mg-tl-time {{
            font-family: {FONT_MONO};
            font-size: 0.74rem;
            color: var(--mg-text-sec);
            font-variant-numeric: tabular-nums;
        }}
        .mg-tl-metrics {{
            font-family: {FONT_MONO};
            font-size: 0.72rem;
            color: var(--mg-text-muted);
            font-variant-numeric: tabular-nums;
        }}
        .mg-tl-msg {{
            font-size: 0.82rem;
            color: var(--mg-text);
            line-height: 1.4;
        }}

        /* Streamlit widget dark polish */
        [data-testid="stExpander"] {{
            background-color: var(--mg-panel) !important;
            border: 1px solid var(--mg-border) !important;
            border-radius: 10px !important;
        }}
        .stMultiSelect [data-baseweb="tag"] {{
            background-color: rgba(34, 211, 238, 0.14) !important;
            border: 1px solid rgba(34, 211, 238, 0.4) !important;
            color: var(--mg-text) !important;
        }}
        [data-testid="stPlotlyChart"] {{
            background: var(--mg-panel);
            border: 1px solid var(--mg-border);
            border-radius: 10px;
            padding: 0.35rem 0.4rem 0.15rem 0.4rem;
        }}

        /* Persistent Mode Banner */
        .mg-mode-banner {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            padding: 0.55rem 1rem;
            border-radius: 8px;
            border: 1px solid var(--mg-border);
            border-left-width: 4px;
            margin-bottom: 0.75rem;
            font-size: 0.84rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }}

        /* Per-Sensor Status Panel */
        .mg-sensor-strip {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.65rem;
            margin-bottom: 0.9rem;
        }}
        .mg-sensor-chip {{
            background: var(--mg-panel);
            border: 1px solid var(--mg-border);
            border-radius: 8px;
            padding: 0.52rem 0.8rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
        }}
        .mg-sensor-name {{
            font-size: 0.75rem;
            font-weight: 600;
            color: var(--mg-text);
        }}
        .mg-sensor-hw {{
            font-family: {FONT_MONO};
            font-size: 0.66rem;
            color: var(--mg-text-muted);
        }}
        .mg-sensor-badge {{
            font-family: {FONT_MONO};
            font-size: 0.66rem;
            font-weight: 700;
            padding: 0.14rem 0.45rem;
            border-radius: 4px;
            text-transform: uppercase;
            white-space: nowrap;
        }}

        /* Anomaly Explanation List */
        .mg-explain-list {{
            margin-top: 0.55rem;
            padding: 0.55rem 0.75rem;
            background: var(--mg-bg);
            border: 1px solid var(--mg-border);
            border-radius: 6px;
        }}
        .mg-explain-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.24rem 0;
            border-bottom: 1px solid var(--mg-border);
            font-size: 0.78rem;
        }}
        .mg-explain-row:last-child {{
            border-bottom: none;
        }}

        /* Data Provenance Footer */
        .mg-provenance-footer {{
            margin-top: 1.25rem;
            padding: 0.65rem 0.95rem;
            background: var(--mg-panel);
            border: 1px solid var(--mg-border);
            border-radius: 8px;
            font-size: 0.74rem;
            color: var(--mg-text-secondary);
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
        }}
        </style>
        """
        ),
        unsafe_allow_html=True,
    )
