"""UI, regression, and end-to-end Streamlit AppTest tests for MotorGuard AI dashboard."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.config import DEMO_THRESHOLDS, LIVE_SENSOR_FIELDS, PROJECT_ROOT
from src.data_generator import generate_motor_data
from src.diagnostics import generate_diagnostic
from src.live_features import compute_window_features
from src.live_store import init_db, insert_reading, start_session
from src.pipeline import get_model, predict_live_windows, process_live_batch, process_motor_batch
from ui.charts import build_feature_contribution_chart, build_telemetry_chart
from ui.components import (
    build_sensor_status_items,
    build_twin_html,
    compute_anomaly_explanation,
    compute_presentation_summary,
    get_data_provenance_text,
    get_mode_banner_text,
)
from ui.theme import OK, register_plotly_template


class TestDashboardUIAndRegression(unittest.TestCase):
    def test_mode_banner_exact_labels(self) -> None:
        self.assertEqual(
            get_mode_banner_text("SIMULATION", "v1", True),
            "Simulation (synthetic data)",
        )
        self.assertEqual(
            get_mode_banner_text("SIMULATION", "v2", True),
            "Simulation (synthetic data)",
        )
        self.assertEqual(
            get_mode_banner_text("LIVE", "v2", False),
            "Live hardware (raw, unscored)",
        )
        self.assertEqual(
            get_mode_banner_text("LIVE", "v1", True),
            "Live hardware — scored by v1 model",
        )
        self.assertEqual(
            get_mode_banner_text("LIVE", "v2", True),
            "Live hardware — scored by v2 model",
        )

    def test_simulation_mode_banner_sensors_and_chart_render(self) -> None:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
        at.run()
        self.assertFalse(at.exception, [e.message for e in at.exception])

        all_md = "\n".join(m.value for m in at.markdown)
        self.assertIn("Simulation (synthetic data)", all_md)
        self.assertIn("Simulated", all_md)
        self.assertIn("Data Provenance:", all_md)

        # Direct chart & sensor panel helper verification
        register_plotly_template()
        m1, s1 = get_model(use_live_model=False)
        sim_df = generate_motor_data("healthy", 60)
        res = process_motor_batch(sim_df, m1, s1, save_logs=False)
        items = build_sensor_status_items(res, "SIMULATION")
        self.assertEqual(len(items), 4)
        self.assertTrue(all(i["status_text"] == "Simulated" for i in items))

        fig = build_telemetry_chart(res, list(LIVE_SENSOR_FIELDS), DEMO_THRESHOLDS)
        self.assertGreaterEqual(len(fig.data), 4)

    def test_all_html_blocks_have_unsafe_allow_html_and_no_commonmark_indents(self) -> None:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
        at.run()
        self.assertFalse(at.exception, [e.message for e in at.exception])

        html_blocks = [
            m for m in at.markdown
            if any(tag in m.value for tag in ("<div", "<span", "<style", "<svg"))
        ]
        self.assertGreaterEqual(len(html_blocks), 10)
        for block in html_blocks:
            self.assertTrue(block.allow_html, f"Missing unsafe_allow_html=True on block: {block.value[:80]}")
            for line in block.value.splitlines():
                self.assertTrue(line.strip() != "", f"Blank line inside HTML block: {block.value[:80]}")
                leading_spaces = len(line) - len(line.lstrip(" "))
                self.assertLess(
                    leading_spaces,
                    4,
                    f"Line has >=4 leading spaces (CommonMark code-block risk): {line[:80]}",
                )

    def test_insufficient_sensors_never_renders_healthy_or_green(self) -> None:
        # 1. Unit check on summary helper
        df_insuff = pd.DataFrame(
            [
                {
                    "timestamp": "2026-12-04T00:00:00+00:00",
                    "voltage_v": 12.0,
                    "current_a": 1.2,
                    "rpm": None,
                    "vibration_rms_g": None,
                    "state": "insufficient_sensors",
                    "scored": False,
                    "diagnostic_status": "INSUFFICIENT_SENSORS",
                    "diagnostic_reason": "Missing rpm and vibration.",
                    "recommendation": "Reconnect sensors.",
                    "sensor_status": {"ina219": "ok", "ir_rpm": "missing", "mpu6050": "missing"},
                }
            ]
        )
        summary = compute_presentation_summary(df_insuff, DEMO_THRESHOLDS, is_live_mode=True)
        self.assertEqual(summary["status"], "INSUFFICIENT SENSORS")
        self.assertIsNone(summary["failure_risk"])
        self.assertTrue(summary["is_insufficient"])

        # 2. Full AppTest against temporary SQLite DB containing insufficient_sensors frames
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "insuff.db"
            init_db(db_path)
            sid = start_session("motor-insuff-test", path=db_path)
            for i in range(12):
                insert_reading(
                    sid,
                    {
                        "timestamp_ms": (i + 1) * 100,
                        "voltage_v": 12.0,
                        "current_a": 1.2,
                        "rpm": None,
                        "vibration_magnitude_g": None,
                        "sensor_status": {"ina219": "ok", "ir_rpm": "missing", "mpu6050": "missing"},
                        "state": "insufficient_sensors",
                    },
                    path=db_path,
                )

            with patch("src.config.LIVE_DB_PATH", db_path), patch("ui.components.LIVE_DB_PATH", db_path):
                at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
                at.run()
                # Select v2 model; Live DB tab (tab 2) has the closed insufficient_sensors session
                at.sidebar.radio[0].set_value("v2 (Live 4-sensor 12-feature)").run()
                self.assertFalse(at.exception, [e.message for e in at.exception])

                db_tab = at.tabs[2]
                db_md = "\n".join(m.value for m in db_tab.markdown)
                self.assertIn("Live hardware — scored by v2 model", db_md)
                self.assertIn("INSUFFICIENT SENSORS", db_md)
                self.assertNotIn(">HEALTHY<", db_md)
                self.assertNotIn(">NOMINAL<", db_md)
                # Verify verdict sections in Live DB tab have no green #10B981
                verdict_blocks = [
                    m.value for m in db_tab.markdown
                    if any(
                        tag in m.value
                        for tag in ("Motor Health Index", "Failure Risk", "Diagnostic Assessment", "mg-timeline")
                    )
                ]
                self.assertGreaterEqual(len(verdict_blocks), 4)
                for block in verdict_blocks:
                    self.assertNotIn(OK, block)

    def test_anomalous_window_shows_explanation_and_diagnostics_message(self) -> None:
        m2, s2 = get_model(use_live_model=True)
        df_fault = generate_motor_data("high_vibration", 60)
        res = process_live_batch(df_fault, model=m2, scaler=s2, thresholds=DEMO_THRESHOLDS)
        latest = res.iloc[-1]
        self.assertEqual(latest["diagnostic_status"], "WARNING")

        items = compute_anomaly_explanation(latest, scaler=s2)
        self.assertGreaterEqual(len(items), 1)
        self.assertEqual(items[0]["feature"], "vibration_rms_g")
        self.assertIn("vibration", latest["diagnostic_reason"].lower())

        # Also verify in AppTest Simulation tab on High Vibration scenario with v2 selected
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
        at.run()
        at.sidebar.radio[0].set_value("v2 (Live 4-sensor 12-feature)").run()
        at.sidebar.selectbox[0].select("High Vibration").run()
        self.assertFalse(at.exception, [e.message for e in at.exception])
        sim_md = "\n".join(m.value for m in at.tabs[0].markdown)
        self.assertIn("Top Contributing Features", sim_md)
        self.assertIn("Vibration RMS", sim_md)
        self.assertIn("Unusually high vibration detected.", sim_md)

    def test_toggle_v1_v2_only_changes_model_not_source_or_mode(self) -> None:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
        at.run()
        self.assertEqual(at.sidebar.radio[0].value, "v1 (Legacy 15-feature)")
        self.assertEqual([t.label for t in at.tabs], ["Simulation", "Live ESP32", "Live DB"])

        # Toggle to v2 while staying in Simulation tab
        at.sidebar.radio[0].set_value("v2 (Live 4-sensor 12-feature)").run()
        self.assertFalse(at.exception)
        sim_md = "\n".join(m.value for m in at.tabs[0].markdown)
        self.assertIn("Simulation (synthetic data)", sim_md)
        self.assertIn("Isolation Forest v2", sim_md)

        # Toggle back to v1
        at.sidebar.radio[0].set_value("v1 (Legacy 15-feature)").run()
        self.assertFalse(at.exception)
        sim_md_v1 = "\n".join(m.value for m in at.tabs[0].markdown)
        self.assertIn("Simulation (synthetic data)", sim_md_v1)
        self.assertIn("Isolation Forest v1", sim_md_v1)

    def test_three_tabs_empty_states_and_no_cross_tab_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_db = Path(tmp) / "does_not_exist.db"
            with patch("src.config.LIVE_DB_PATH", missing_db), patch("ui.components.LIVE_DB_PATH", missing_db):
                at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
                at.run()
                self.assertFalse(at.exception, [e.message for e in at.exception])
                self.assertEqual([t.label for t in at.tabs], ["Simulation", "Live ESP32", "Live DB"])

                # Tab 0 (Simulation): populated synthetic data
                sim_md = "\n".join(m.value for m in at.tabs[0].markdown)
                self.assertIn("Simulation (synthetic data)", sim_md)
                self.assertGreaterEqual(len(at.tabs[0].dataframe), 1)
                self.assertGreaterEqual(len(at.tabs[0].expander), 1)

                # Tab 1 (Live ESP32): empty state, zero data/charts fabricated
                esp_info = "\n".join(i.value for i in at.tabs[1].info)
                self.assertIn("No live hardware connected", esp_info)
                self.assertEqual(len(at.tabs[1].dataframe), 0)
                self.assertEqual(len(at.tabs[1].expander), 0)

                # Tab 2 (Live DB): empty state, zero data/charts fabricated
                db_info = "\n".join(i.value for i in at.tabs[2].info)
                self.assertIn("No logged sessions yet", db_info)
                self.assertEqual(len(at.tabs[2].dataframe), 0)
                self.assertEqual(len(at.tabs[2].expander), 0)

    def test_false_healthy_warning_regression_v1_and_v2(self) -> None:
        # Reproduce v2 raw outlier windows on healthy_data.csv (indices [133, 490] used to emit false WARNING)
        m2, s2 = get_model(use_live_model=True)
        hd = pd.read_csv("data/healthy_data.csv")
        frames = [
            {
                "voltage_v": float(r["voltage_v"]),
                "current_a": float(r["current_a"]),
                "rpm": float(r["rpm"]),
                "vibration_magnitude_g": float(r["vibration_rms_g"]),
            }
            for _, r in hd.iterrows()
        ]
        windows = compute_window_features(frames, window_size=10)
        scored = predict_live_windows(windows, m2, s2)
        raw_outliers = sum(1 for w in scored if w["is_anomaly"])
        # Confirm raw model still finds isolated statistical outliers, yet 3-consecutive rule yields 0 WARNINGs
        self.assertGreater(raw_outliers, 0)
        self.assertEqual(sum(1 for w in scored if w["ai_status"] == "WARNING"), 0)

        res_v2 = process_live_batch(hd, m2, s2, thresholds=DEMO_THRESHOLDS)
        self.assertEqual(int((res_v2["diagnostic_status"] == "WARNING").sum()), 0)

        # Confirm real fault scenario still triggers WARNINGs normally
        res_fault = process_live_batch(
            generate_motor_data("high_vibration", 200), m2, s2, thresholds=DEMO_THRESHOLDS
        )
        self.assertGreater(int((res_fault["diagnostic_status"] == "WARNING").sum()), 0)

    def test_provenance_footer_never_guesses(self) -> None:
        txt_v2 = get_data_provenance_text(use_live_model=True, score_with_ai=True)
        self.assertIn("synthetic healthy data", txt_v2.lower())
        txt_raw = get_data_provenance_text(use_live_model=True, score_with_ai=False)
        self.assertIn("no isolation forest model active", txt_raw.lower())

    def test_twin_html_bundle_self_contained_and_no_healthy_on_null(self) -> None:
        bundle = build_twin_html(
            {
                "status": "HEALTHY",
                "rpm": 1245.0,
                "vibration_rms_g": 0.145,
                "voltage_v": 12.1,
                "current_a": 1.18,
                "fault_type": "None Detected",
            }
        )
        self.assertNotIn("Digital Twin: awaiting model", bundle)
        self.assertNotIn("cdnjs.cloudflare.com", bundle)
        self.assertNotIn("fonts.googleapis.com", bundle)
        self.assertIn("window.MotorTwin.init(stage)", bundle)
        self.assertIn("window.MotorTwin.update(window.__MOTORGUARD_TWIN_STATE__)", bundle)
        self.assertIn("THREE", bundle)

        m = re.search(r"window\.__MOTORGUARD_TWIN_STATE__\s*=\s*(\{.*?\});", bundle)
        self.assertIsNotNone(m)
        payload = json.loads(m.group(1))
        self.assertEqual(payload["status"], "HEALTHY")
        self.assertEqual(payload["rpm"], 1245.0)
        self.assertEqual(payload["vibration_magnitude_g"], 0.145)

        # Hard rule: null required sensor never produces HEALTHY visuals even if caller passed HEALTHY
        bundle_null = build_twin_html(
            {
                "status": "HEALTHY",
                "rpm": None,
                "vibration_rms_g": 0.14,
                "voltage_v": 12.0,
                "current_a": 1.1,
                "fault_type": "None Detected",
            }
        )
        m_null = re.search(r"window\.__MOTORGUARD_TWIN_STATE__\s*=\s*(\{.*?\});", bundle_null)
        self.assertIsNotNone(m_null)
        payload_null = json.loads(m_null.group(1))
        self.assertEqual(payload_null["status"], "INSUFFICIENT SENSORS")
        self.assertIsNone(payload_null["rpm"])
        self.assertIn(">INSUFFICIENT SENSORS<", bundle_null)

    def test_twin_renders_live_state_across_all_three_tabs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "live_tabs.db"
            init_db(db_path)

            # Open active session with healthy operating readings -> drives Live ESP32 tab
            open_sid = start_session("motor-esp32-open", path=db_path)
            for i in range(15):
                insert_reading(
                    open_sid,
                    {
                        "timestamp_ms": (i + 1) * 100,
                        "voltage_v": 12.0 + (0.05 if i % 2 == 0 else -0.05),
                        "current_a": 1.2 + (0.04 if i % 2 == 0 else -0.04),
                        "rpm": 1200.0 + (15.0 if i % 2 == 0 else -15.0),
                        "vibration_magnitude_g": 0.15 + (0.01 if i % 2 == 0 else -0.01),
                        "sensor_status": {"ina219": "ok", "ir_rpm": "ok", "mpu6050": "ok"},
                        "state": "ok",
                    },
                    path=db_path,
                )

            # Second session (missing IR RPM + MPU6050) -> most recent in Live DB dropdown
            db_sid = start_session("motor-db-insuff", path=db_path)
            for i in range(12):
                insert_reading(
                    db_sid,
                    {
                        "timestamp_ms": (i + 1) * 100,
                        "voltage_v": 11.9,
                        "current_a": 1.1,
                        "rpm": None,
                        "vibration_magnitude_g": None,
                        "sensor_status": {"ina219": "ok", "ir_rpm": "missing", "mpu6050": "missing"},
                        "state": "insufficient_sensors",
                    },
                    path=db_path,
                )
            # Close db_sid so Live ESP32 picks open_sid while Live DB picks db_sid first
            from src.live_store import end_session
            end_session(db_sid, path=db_path)

            captured_htmls: list[str] = []

            def _capture_html(body: str, **kwargs):
                captured_htmls.append(body)

            with (
                patch("src.config.LIVE_DB_PATH", db_path),
                patch("ui.components.LIVE_DB_PATH", db_path),
                patch("ui.components.components.html", side_effect=_capture_html),
            ):
                at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
                at.run()
                at.sidebar.radio[0].set_value("v2 (Live 4-sensor 12-feature)").run()
                self.assertFalse(at.exception, [e.message for e in at.exception])

            # Final rerun renders Simulation, Live ESP32, and Live DB tabs in order (last 3 calls)
            self.assertGreaterEqual(len(captured_htmls), 3)
            sim_html, esp_html, db_html = captured_htmls[-3:]

            sim_state = json.loads(
                re.search(r"window\.__MOTORGUARD_TWIN_STATE__\s*=\s*(\{.*?\});", sim_html).group(1)
            )
            esp_state = json.loads(
                re.search(r"window\.__MOTORGUARD_TWIN_STATE__\s*=\s*(\{.*?\});", esp_html).group(1)
            )
            db_state = json.loads(
                re.search(r"window\.__MOTORGUARD_TWIN_STATE__\s*=\s*(\{.*?\});", db_html).group(1)
            )

            self.assertEqual(sim_state["status"], "HEALTHY")
            self.assertEqual(esp_state["status"], "HEALTHY")
            self.assertAlmostEqual(esp_state["rpm"], 1215.0, places=1)
            self.assertGreater(esp_state["vibration_magnitude_g"], 0.1)
            self.assertEqual(db_state["status"], "INSUFFICIENT SENSORS")
            self.assertIsNone(db_state["rpm"])
            self.assertIsNone(db_state["vibration_magnitude_g"])

    def test_no_temperature_anywhere_in_ui_v1_or_v2(self) -> None:
        captured_htmls: list[str] = []

        def _capture_html(body: str, **kwargs):
            captured_htmls.append(body)

        with patch("ui.components.components.html", side_effect=_capture_html):
            at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
            at.run()
            self.assertFalse(at.exception, [e.message for e in at.exception])
            for mode_label in ("v1 (Legacy 15-feature)", "v2 (Live 4-sensor 12-feature)"):
                at.sidebar.radio[0].set_value(mode_label).run()
                self.assertFalse(at.exception, [e.message for e in at.exception])
                sim_md = "\n".join(m.value for m in at.tabs[0].markdown)
                self.assertNotIn("temperature", sim_md.lower())
                self.assertEqual(len(at.tabs[0].multiselect[0].options), 4)
                self.assertNotIn("Motor Temperature", at.tabs[0].multiselect[0].options)
                self.assertEqual(list(at.tabs[0].dataframe[0].value.columns).count("Temperature (°C)"), 0)
                self.assertNotIn("High Temperature", at.sidebar.selectbox[0].options)
                self.assertEqual(len(at.sidebar.number_input), 5)

        self.assertGreaterEqual(len(captured_htmls), 1)
        m = re.search(r"window\.__MOTORGUARD_TWIN_STATE__\s*=\s*(\{.*?\});", captured_htmls[-1])
        self.assertIsNotNone(m)
        self.assertNotIn("temperature", m.group(1).lower())


if __name__ == "__main__":
    unittest.main()
