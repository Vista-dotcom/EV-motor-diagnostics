# MotorGuard AI — Phase 2 Software Implementation Tasklist

*(Actionable plan derived from `reports/phase2_software_audit.md`; do not execute until audit is reviewed.)*

---

## 1. Live Ingestion & Schema Tasks
- [ ] **1.1** Add `src/live_buffer.py` with a persistent background serial reader (`collections.deque(maxlen=500)`) so `app.py` never calls `open_serial_connection()` (`time.sleep(2)`) on every UI rerun.
- [ ] **1.2** Update `src/data_reader.py:parse_serial_line()` to accept partial sensor payloads (allowing `motor_temp_c: null` when `DS18B20` is disconnected, `power_w`, `ambient_temp_c`, `ambient_humidity_pct`, and `vibration_raw`).
- [ ] **1.3** Keep `DHT22` (`ambient_temp_c`, `ambient_humidity_pct`) strictly separated from `motor_temp_c` (`DS18B20`).

## 2. Preprocessing, Diagnostics & ML Gating
- [ ] **2.1** Update `src/data_processor.py:validate_readings()` so missing/disconnected optional channels do not drop entire rows in Live mode.
- [ ] **2.2** Gate `IsolationForest` inference in `src/pipeline.py` when required calibrated channels (`motor_temp_c` or calibrated `vibration_rms_g`) are unavailable, surfacing an explicit `"AI Inference Paused — Missing/Uncalibrated Sensor"` status instead of crashing.
- [ ] **2.3** Update `ui/components.py:compute_presentation_summary()` to remove unvalidated Remaining Useful Life (`Est. Time-to-Failure`) claims in Live mode unless backed by validated degradation evidence.

## 3. Three.js Digital Twin Integration
- [ ] **3.1** Integrate `motor-twin-preview/3d.js` into `ui/components.py:render_twin(state: dict)` (replacing the wireframe placeholder).
- [ ] **3.2** Align state keys (`vibration_g` vs `vibration_rms_g`) and update `3d.js` label `"MPU6050 IMU"` to `"Vibration Sensor"` until hardware model is confirmed.
- [ ] **3.3** Verify `irSensor` and `motor` fan/disc alignment (`x=8, z=-17`) and expose `Reset Camera` / `Show Labels` controls in the UI.

## 4. Cleanup & Pre-Live Integration Tests
- [ ] **4.1** Remove 0-byte `src/healthy_data.csv` duplicate.
- [ ] **4.2** Add `tests/test_live_ingestion.py`:
  - Partial JSON frame parsing (`DS18B20` disconnected, `DHT22` present, `INA219` `power_w` present).
  - Non-blocking ring-buffer serial ingestion mock test.
  - Graceful ML gating when `motor_temp_c` is `None`.
  - `AppTest` regression across Simulation & Live modes.
  - `MotorTwin` state-payload contract test.
