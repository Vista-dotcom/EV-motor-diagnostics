# MotorGuard AI — Phase 2 Software Audit

**Scope**: Read-only technical audit of `EV-motor-diagnostics/` and `motor-twin-preview/` for SustainIQ hackathon live hardware integration.  
**Status**: No existing code, models, datasets, or firmware were modified during this audit.

---

## 1. Current Architecture Map

| Layer | Files | Responsibility |
|---|---|---|
| **Config** | `src/config.py` | Paths, `SENSOR_FIELDS` (5 channels), `SERIAL_PORT`/`SERIAL_BAUDRATE`, `HEALTHY_BASELINE`, `DEMO_THRESHOLDS`, `ANOMALY_CONTAMINATION = 0.005` |
| **Ingestion** | `src/data_reader.py`, `src/data_generator.py` | `parse_serial_line()`, `open_serial_connection()`, `read_serial_record()`, `stream_serial_records()` (USB Serial JSON); `generate_motor_data()` (Gaussian simulation) |
| **Preprocessing** | `src/data_processor.py` | `validate_readings()` (NaN/Inf/UTC/dedup/sort), `extract_features(window_size=10)` |
| **ML Inference** | `src/anomaly_detector.py`, `models/*.pkl` | `prepare_features()` (15 features), `StandardScaler`, `IsolationForest(n_estimators=200, contamination=0.005)` |
| **Diagnostics & Pipeline** | `src/diagnostics.py`, `src/pipeline.py`, `src/data_logger.py` | `process_motor_batch()` (3-consecutive-flag filter after warmup), `generate_diagnostic()`, CSV logging |
| **Phase 1 Datasets** | `src/dataset_adapter.py`, `src/dataset_validator.py`, `src/feature_extraction.py`, `src/generate_dataset_reports.py` | Paderborn `K001` (80 `.mat`), Bacha raw ADC (`10,892` rows), Prototype CSV (`500` rows) |
| **Streamlit UI** | `app.py`, `ui/theme.py`, `ui/charts.py`, `ui/components.py`, `.streamlit/config.toml` | Dark industrial dashboard, IST timestamps, `render_twin(state: dict)` wireframe placeholder |
| **3D Digital Twin** | `motor-twin-preview/3d.js`, `motor-twin-preview/index.html` | Standalone Three.js `r128` hardware board (`MotorTwin.init/update/setLabels/resetCamera`) |

---

## 2. ESP32 Data Ingestion & Transport Audit

- **Implemented (`src/data_reader.py`)**:
  - `open_serial_connection(port)` opens USB Serial at `115200` baud (`timeout=1`) and executes `time.sleep(2)` for ESP32 reset.
  - `parse_serial_line(line)` decodes UTF-8, parses JSON, requires all 5 `SENSOR_FIELDS` (`rpm`, `vibration_rms_g`, `temperature_c`, `voltage_v`, `current_a`), rejects non-finite values, and injects local timestamp if missing.
  - **Verified Issue**: `app.py:_acquire_live_batch()` opens and closes the serial port on **every Streamlit rerun** and reads at most 30 frames. Combined with `time.sleep(2)` in `open_serial_connection()`, this blocks `st.fragment(run_every=2)` auto-refresh and drops frames between reruns.
  - **Verified Issue**: No Wi-Fi / HTTP / WebSocket / MQTT transport exists; only blocking USB Serial (`pyserial`) is implemented.
  - **Verified Issue**: `parse_serial_line()` raises `ValueError` if **any** of the 5 `SENSOR_FIELDS` is missing — incompatible with the current hardware where `DS18B20` (`temperature_c`) is **not connected**.

---

## 3. Data Schema vs. Current Hardware Mismatches

| Hardware Component | Actual Capability | Software Expectation (`src/config.py`) | Mismatch / Risk |
|---|---|---|---|
| **ESP32** | Microcontroller / serial or Wi-Fi host | Expects JSON lines with all 5 `SENSOR_FIELDS` | No partial-frame / `null` sensor support |
| **INA219** | Bus voltage (`V`), shunt current (`A`), power (`W`) | `voltage_v`, `current_a` (no `power_w` field) | `power_w` is ignored/dropped |
| **Vibration Sensor** | **Model & output type TBD** (do not assume MPU6050) | `vibration_rms_g` (expects RMS in `g`) | Raw analog/digital vibration output cannot be assumed to be `g` without calibration |
| **IR Sensor** | Pulse / RPM | `rpm` | Matches if firmware computes RPM |
| **DS18B20** | **Currently NOT connected** | `temperature_c` (required in `REQUIRED_FIELDS` & `FEATURE_COLUMNS`) | **Blocking**: `validate_readings()` drops any row with `NaN` `temperature_c`, and `prepare_features()` raises `ValueError` |
| **DHT22** | Ambient temperature (`°C`) & humidity (`%RH`) | Not in `SENSOR_FIELDS` | Must **not** be mapped to `temperature_c` (motor temp) |
| **OLED** | Local hardware display | Not applicable to ingestion | — |

---

## 4. Simulation vs. Live Mode Leakage Audit

- **Verified (`app.py`)**:
  - `mode_choice` (`"Simulation"` vs `"Live (ESP32)"`) cleanly separates `generate_motor_data()` from `_acquire_live_batch()`.
  - When Live mode fails to connect or receives 0 frames, `app.py` displays `st.warning(...)` and returns early **without** falling back to `generate_motor_data()`.
  - **Verified Issue**: `compute_presentation_summary()` (`ui/components.py`) and `build_feature_contribution_chart()` (`ui/charts.py`) normalize live readings against `HEALTHY_BASELINE` (`1200 RPM, 0.15 g, 38 °C, 12 V, 1.2 A`), which is a simulation/prototype constant, not calibrated to the physical motor.
  - **Verified Issue**: `ui/components.py:compute_presentation_summary()` computes `Est. Time-to-Failure` (`ttf_text`) from heuristic penalty scores; this must not be presented as validated Remaining Useful Life (RUL) in Live mode.

---

## 5. Known Dashboard Issues Investigation

1. **Three false healthy-state `WARNING` alerts**:
   - **Verified History & Root Cause**: Previously, `ANOMALY_CONTAMINATION = 0.03` + single-sample `ai_prediction == -1` in `src/pipeline.py` caused 3–15 false `WARNING`s on `healthy`.
   - **Current State**: Fixed in `src/config.py` (`0.005`), retrained `models/*.pkl`, and `src/pipeline.py` (`warmup_end = 9` + 3-consecutive-flag rule). Verified `0` warnings across `healthy` (`n=50..500`, seeds `42..54`).
2. **UTC timestamp handling**:
   - **Verified**: `src/data_processor.py:validate_readings()` converts timestamps with `utc=True`. `app.py` now converts `results["timestamp"]` to `Asia/Kolkata`, and `ui/charts.py:_to_ist_wall_time()` converts to wall-clock IST. Any external caller of `process_motor_batch()` still receives UTC timestamps.
3. **Raw alert-column names**:
   - **Verified**: `ui/components.py` (`render_alert_feed`, `render_raw_data_expander`) and `ui/theme.py` (`SENSOR_META`) map all 5 raw column names to readable labels.
4. **Sensor availability & missing-value handling**:
   - **Verified Bug**: `src/data_processor.py:validate_readings()` runs `df.dropna(subset=REQUIRED_FIELDS)`. If `DS18B20` is disconnected (`temperature_c = None/NaN`), **100% of live rows are dropped**, raising `ValueError("No valid readings remain after cleaning.")`.

---

## 6. Isolation Forest Preprocessing & Pipeline Audit

- **Training Data**: `data/healthy_data.csv` (500 synthetic Gaussian rows, **not** real hardware measurements).
- **Features (`FEATURE_COLUMNS`, 15 total)**: 5 raw (`rpm`, `vibration_rms_g`, `temperature_c`, `voltage_v`, `current_a`) + 5 `rolling_mean_10` + 5 `rolling_std_10`.
- **Consistency**: Both `train_anomaly_model()` and `predict_anomalies()` call `prepare_features()`, so feature order and `StandardScaler` scaling are consistent.
- **Cold-start edge effect**: `rolling(window=10, min_periods=1)` yields `rolling_std_10 = 0` at index 0, which is outside the training distribution.

---

## 7. Three.js Digital Twin (`motor-twin-preview/3d.js`) Audit

- **Shared State**: `MotorTwin.update(next)` expects `{rpm, vibration_g, temperature_c, voltage_v, current_a, status, fault}`. Note key name mismatch: `3d.js` uses `vibration_g`, whereas `ui/components.py` `twin_state` currently passes `vibration_rms_g`.
- **Motor Condition Updates**: `animate()` smoothly lerps numeric values and switches `status`/`fault` immediately; drives motor shake (`amp`), body color (`tempColor`), LEDs, relay arm, buzzer ring, and fault glows (`bearing`, `overheat`, `overcurrent`, `imbalance`).
- **Component Positioning & Overlaps**:
  - **Verified**: `3d.js` labels `PART["mpu6050"]` as `"MPU6050 IMU"`, whereas actual hardware vibration sensor model is **unconfirmed**.
  - **Suspected**: `POS` coordinates are marked `ASSUMED POSITION` in `3d.js`; `irSensor` (`x=8, z=-17`) and `motor` fan/disc (`motor.x=-35 + 30 + 6 + 7 = +8`) align along `x=8, z=-17`, which should be visually verified against the physical board.
- **Fan RPM Animation vs. Actual RPM**:
  - **Verified**: `targetSpin = critical ? 0 : Math.min(state.rpm * Math.PI / 30 * 0.02, 8)` — scaled down 50× (`0.02`) for visual clarity, and **stops** (`0`) when `status === "CRITICAL"`.
- **Camera Reset Behavior**:
  - **Verified**: `resetCamera()` resets `goal.theta`, `goal.phi`, `goal.radius = 260`, and `panGoal.set(0, 0, 0)`, smoothly lerping back. Idle auto-rotate resumes 5 s after last pointer interaction.

---

## 8. Existing Tests & Missing Integration Tests

- **Existing**: `tests/test_phase1_datasets.py` (8 tests covering Paderborn, Bacha, Prototype CSV, validation, feature extraction, and report reproducibility — all passing).
- **Missing**:
  - Serial / live ingestion tests with partial/disconnected sensors (`DS18B20` = `None`).
  - `AppTest` regression suite in `tests/`.
  - `MotorTwin` state-contract test (verifying `vibration_g` vs `vibration_rms_g` and `status` mapping).

---

## 9. Proposed Canonical Sensor Data Schema

```json
{
  "timestamp": "2026-12-04T03:30:47+05:30",
  "source_mode": "LIVE | SIMULATION",
  "rpm": 1200.0,
  "vibration_raw": 512.0,
  "vibration_rms_g": null,
  "motor_temp_c": null,
  "ambient_temp_c": 29.4,
  "ambient_humidity_pct": 54.0,
  "voltage_v": 12.05,
  "current_a": 1.18,
  "power_w": 14.22,
  "sensor_status": {
    "ds18b20": "DISCONNECTED",
    "vibration": "UNCALIBRATED",
    "ina219": "OK",
    "ir_rpm": "OK",
    "dht22": "OK"
  }
}
```

---

## 10. Proposed Live Ingestion Architecture

1. **Persistent Serial Worker (`src/live_buffer.py`)**: Background thread (or `st.session_state` persistent `serial.Serial` handle) reading newline-delimited JSON into a thread-safe `collections.deque(maxlen=500)` — eliminates the 2-second `open_serial_connection` blocking per Streamlit rerun.
2. **Schema Normalizer**: Accepts partial frames (`motor_temp_c: null` when `DS18B20` is disconnected, `dht22` ambient fields kept separate, `ina219` `power_w` preserved).
3. **Graceful Degradation**: Threshold/rule diagnostics evaluate only connected & calibrated channels; Isolation Forest inference is gated or explicitly marked `UNAVAILABLE (missing motor_temp_c / uncalibrated vibration)` until all required calibrated channels are online.

---

## 11. Bugs Ranked by Severity

| Severity | Status | File & Function | Evidence |
|---|---|---|---|
| **CRITICAL** | Verified | `src/data_processor.py:validate_readings()`, `src/data_reader.py:parse_serial_line()` | Disconnected `DS18B20` (`temperature_c = NaN/None`) causes `parse_serial_line` to reject frames or `dropna(subset=REQUIRED_FIELDS)` to drop 100% of live rows. |
| **HIGH** | Verified | `app.py:_acquire_live_batch()`, `src/data_reader.py:open_serial_connection()` | Re-opening serial port + `time.sleep(2)` on every rerun blocks `st.fragment(run_every=2)` and drops frames. |
| **HIGH** | Verified | `src/config.py:SENSOR_FIELDS`, `app.py` | `DHT22` ambient temp/humidity and `INA219` `power_w` are unsupported; uncalibrated vibration sensor cannot be assumed to output `g`. |
| **MEDIUM** | Verified | `ui/components.py:render_twin()`, `motor-twin-preview/3d.js:update()` | Key mismatch: `app.py` passes `vibration_rms_g`, while `3d.js` reads `vibration_g`. `3d.js` also labels the vibration sensor `MPU6050 IMU`. |
| **MEDIUM** | Verified | `ui/components.py:compute_presentation_summary()` | Displays heuristic `Est. Time-to-Failure` (`ttf_text`) without validated RUL evidence. |
| **LOW** | Verified | `src/healthy_data.csv` | 0-byte empty duplicate file causes `EmptyDataError` if read. |
