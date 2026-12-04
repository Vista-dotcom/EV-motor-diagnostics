"""Resilient ESP32 serial-to-SQLite live telemetry logger for MotorGuard AI."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import serial

from src.config import (
    LIVE_DB_PATH,
    LIVE_LOG_FILE,
    SERIAL_BAUDRATE,
    SERIAL_PORT,
    SERIAL_TIMEOUT,
)
from src.live_store import end_session, init_db, insert_reading, start_session


def _setup_logger(log_file: str | Path = LIVE_LOG_FILE) -> logging.Logger:
    """Configure a logger that writes to data/live/live_logger.log and stdout."""
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(f"motorguard.live_logger.{log_path.resolve()}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter(
            fmt="%(asctime)sZ [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        formatter.converter = time.gmtime

        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    return logger


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _safe_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return int(num)


def parse_frame(line: bytes | str) -> dict[str, Any] | None:
    """
    Parse one ESP32 serial JSON line into a canonical live reading dict, or None if malformed.

    - Supports INA219 (voltage_v, current_a, power_w), MPU6050 (vibration_ax/ay/az,
      computed instantaneous vibration_magnitude_g), and IR sensor (rpm).
    - Missing sensors remain None (NULL); never 0 or fabricated.
    - Isolated from DB logic so firmware format changes stay localized here.
    """
    if line is None:
        return None

    if isinstance(line, bytes):
        line = line.decode("utf-8", errors="replace")

    if not isinstance(line, str):
        return None

    text = line.strip()
    if not text:
        return None

    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None

    if not isinstance(payload, dict):
        return None

    voltage_v = _safe_float(payload.get("voltage_v"))
    current_a = _safe_float(payload.get("current_a"))
    power_w = _safe_float(payload.get("power_w"))
    rpm = _safe_float(payload.get("rpm"))

    ax = _safe_float(payload.get("vibration_ax"))
    ay = _safe_float(payload.get("vibration_ay"))
    az = _safe_float(payload.get("vibration_az"))
    vibration_magnitude_g = _safe_float(payload.get("vibration_magnitude_g"))

    if vibration_magnitude_g is None and ax is not None and ay is not None and az is not None:
        vibration_magnitude_g = math.sqrt((ax * ax + ay * ay + az * az) / 3.0)

    timestamp_ms = _safe_int(payload.get("timestamp_ms"))

    # Build per-sensor availability status without fabricating missing values
    fw_status = payload.get("sensor_status")
    sensor_status: dict[str, str] = (
        dict(fw_status) if isinstance(fw_status, dict) else {}
    )
    sensor_status.setdefault(
        "ina219",
        "ok" if (voltage_v is not None and current_a is not None) else "missing",
    )
    sensor_status.setdefault(
        "mpu6050",
        "ok" if vibration_magnitude_g is not None else "missing",
    )
    sensor_status.setdefault(
        "ir_rpm",
        "ok" if rpm is not None else "missing",
    )

    present_core = [voltage_v, current_a, rpm, vibration_magnitude_g]
    if all(v is None for v in present_core) and power_w is None:
        state = "disconnected"
    elif all(v is not None for v in present_core):
        state = "ok"
    else:
        state = "insufficient_sensors"

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "timestamp_ms": timestamp_ms,
        "voltage_v": voltage_v,
        "current_a": current_a,
        "power_w": power_w,
        "rpm": rpm,
        "vibration_ax": ax,
        "vibration_ay": ay,
        "vibration_az": az,
        "vibration_magnitude_g": vibration_magnitude_g,
        "sensor_status": sensor_status,
        "state": state,
    }


class LiveSerialLogger:
    """Resilient serial reader loop that persists ESP32 telemetry into SQLite."""

    def __init__(
        self,
        port: str | None = SERIAL_PORT,
        baudrate: int = SERIAL_BAUDRATE,
        timeout: float = SERIAL_TIMEOUT,
        motor_id: str = "ev-motor-01",
        notes: str = "",
        db_path: str | Path = LIVE_DB_PATH,
        log_file: str | Path = LIVE_LOG_FILE,
        base_backoff_s: float = 1.0,
        max_backoff_s: float = 30.0,
        serial_factory: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.motor_id = motor_id
        self.notes = notes
        self.db_path = Path(db_path)
        self.log_file = Path(log_file)
        self.base_backoff_s = float(base_backoff_s)
        self.max_backoff_s = float(max_backoff_s)
        self.serial_factory = serial_factory or serial.Serial
        self.sleep_fn = sleep_fn

        self.logger = _setup_logger(self.log_file)
        self.dropped_lines_count = 0
        self.valid_frames_count = 0
        self.reconnect_count = 0

    def close(self) -> None:
        """Close logger handlers so log files are flushed and unlocked."""
        for handler in list(self.logger.handlers):
            handler.flush()
            handler.close()
            self.logger.removeHandler(handler)

    def process_line(self, session_id: int, raw_line: bytes | str) -> bool:
        """Parse one serial line and persist it; return True if stored, False if dropped."""
        frame = parse_frame(raw_line)
        if frame is None:
            self.dropped_lines_count += 1
            self.logger.warning(
                "Malformed/dropped serial line (total_dropped=%d)",
                self.dropped_lines_count,
            )
            return False

        insert_reading(session_id, frame, path=self.db_path)
        self.valid_frames_count += 1
        return True

    def run(
        self,
        max_iterations: int | None = None,
        stop_event: threading.Event | None = None,
    ) -> int:
        """
        Run the serial ingestion loop with capped exponential backoff on disconnects.

        Returns the session_id created for this run.
        """
        init_db(self.db_path)
        session_id = start_session(self.motor_id, self.notes, path=self.db_path)
        self.logger.info(
            "Session started: session_id=%d motor_id=%s port=%s db=%s",
            session_id,
            self.motor_id,
            self.port,
            self.db_path,
        )

        backoff = self.base_backoff_s
        conn = None
        iterations = 0

        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    break
                if max_iterations is not None and iterations >= max_iterations:
                    break
                iterations += 1

                if conn is None:
                    if not self.port:
                        self.reconnect_count += 1
                        self.logger.warning(
                            "Serial port not configured (reconnect_attempt=%d, backoff=%.2fs)",
                            self.reconnect_count,
                            backoff,
                        )
                        self.sleep_fn(backoff)
                        backoff = min(backoff * 2.0, self.max_backoff_s)
                        continue
                    try:
                        conn = self.serial_factory(
                            port=self.port,
                            baudrate=self.baudrate,
                            timeout=self.timeout,
                        )
                        self.logger.info(
                            "Connected to serial port %s at %d baud",
                            self.port,
                            self.baudrate,
                        )
                        backoff = self.base_backoff_s
                    except (serial.SerialException, OSError, ValueError) as exc:
                        self.reconnect_count += 1
                        self.logger.error(
                            "Serial connect failed on %s: %s (reconnect_attempt=%d, backoff=%.2fs)",
                            self.port,
                            exc,
                            self.reconnect_count,
                            backoff,
                        )
                        conn = None
                        self.sleep_fn(backoff)
                        backoff = min(backoff * 2.0, self.max_backoff_s)
                        continue

                try:
                    raw_line = conn.readline()
                except (serial.SerialException, OSError) as exc:
                    self.reconnect_count += 1
                    self.logger.error(
                        "Serial read dropped on %s: %s (reconnect_attempt=%d, backoff=%.2fs)",
                        self.port,
                        exc,
                        self.reconnect_count,
                        backoff,
                    )
                    try:
                        conn.close()
                    except Exception:
                        pass
                    conn = None
                    self.sleep_fn(backoff)
                    backoff = min(backoff * 2.0, self.max_backoff_s)
                    continue

                if raw_line:
                    self.process_line(session_id, raw_line)
                    backoff = self.base_backoff_s

        except KeyboardInterrupt:
            self.logger.info("Live logger interrupted by user.")
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            end_session(session_id, path=self.db_path)
            self.logger.info(
                "Session ended: session_id=%d valid_frames=%d dropped_lines=%d reconnects=%d",
                session_id,
                self.valid_frames_count,
                self.dropped_lines_count,
                self.reconnect_count,
            )

        return session_id
