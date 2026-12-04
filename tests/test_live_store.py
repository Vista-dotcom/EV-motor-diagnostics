"""Unit and concurrency tests for src/live_store.py and src/live_logger.py."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

import serial

from src.config import LIVE_DB_PATH
from src.live_logger import LiveSerialLogger, parse_frame
from src.live_store import (
    end_session,
    init_db,
    insert_reading,
    query_readings,
    start_session,
)


class _FlakySerial:
    """Mock serial port that raises once on readline, then yields valid & malformed frames."""

    def __init__(self, lines: list[bytes], fail_on_read_idx: int = 1) -> None:
        self._lines = list(lines)
        self._idx = 0
        self._fail_on_read_idx = fail_on_read_idx
        self._failed_once = False
        self.closed = False

    def readline(self) -> bytes:
        if not self._failed_once and self._idx == self._fail_on_read_idx:
            self._failed_once = True
            raise serial.SerialException("Simulated USB disconnect")
        if self._idx >= len(self._lines):
            return b""
        val = self._lines[self._idx]
        self._idx += 1
        return val

    def close(self) -> None:
        self.closed = True


class TestLiveStoreAndLogger(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_motorguard.db"
        self.log_path = Path(self.tmp_dir.name) / "test_live.log"

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_config_live_db_path(self) -> None:
        self.assertTrue(str(LIVE_DB_PATH).replace("\\", "/").endswith("data/live/motorguard.db"))

    def test_init_db_tables_indices_wal_and_idempotent(self) -> None:
        init_db(self.db_path)
        init_db(self.db_path)  # idempotent second call

        conn = sqlite3.connect(str(self.db_path))
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table';"
                ).fetchall()
            }
            self.assertIn("sessions", tables)
            self.assertIn("readings", tables)

            indices = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='index';"
                ).fetchall()
            }
            self.assertIn("idx_readings_session_ts", indices)
            self.assertIn("idx_readings_session_id", indices)

            journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            self.assertEqual(str(journal_mode).lower(), "wal")

            # Confirm no temperature/humidity columns exist
            cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(readings);").fetchall()
            }
            self.assertNotIn("temperature_c", cols)
            self.assertNotIn("humidity", cols)
        finally:
            conn.close()

    def test_start_and_end_session_idempotent(self) -> None:
        init_db(self.db_path)
        sid = start_session("motor-bench-1", "initial run", path=self.db_path)
        self.assertGreater(sid, 0)

        ended_first = end_session(sid, path=self.db_path)
        self.assertTrue(ended_first)

        conn = sqlite3.connect(str(self.db_path))
        try:
            row1 = conn.execute(
                "SELECT start_time_utc, end_time_utc FROM sessions WHERE id=?;", (sid,)
            ).fetchone()
            self.assertIsNotNone(row1[0])
            self.assertIsNotNone(row1[1])
            first_end_ts = row1[1]
        finally:
            conn.close()

        ended_second = end_session(sid, path=self.db_path)
        self.assertFalse(ended_second)

        conn = sqlite3.connect(str(self.db_path))
        try:
            row2 = conn.execute(
                "SELECT end_time_utc FROM sessions WHERE id=?;", (sid,)
            ).fetchone()
            self.assertEqual(row2[0], first_end_ts)
        finally:
            conn.close()

    def test_insert_query_nulls_and_out_of_order_timestamps(self) -> None:
        init_db(self.db_path)
        sid = start_session("motor-bench-1", path=self.db_path)

        insert_reading(
            sid,
            {
                "timestamp_ms": 300,
                "voltage_v": 12.1,
                "current_a": 1.25,
                "power_w": 15.125,
                "rpm": 1200.0,
                "vibration_ax": 0.1,
                "vibration_ay": 0.2,
                "vibration_az": 0.3,
                "vibration_magnitude_g": 0.216,
                "sensor_status": {"ina219": "ok", "mpu6050": "ok", "ir_rpm": "ok"},
                "state": "ok",
            },
            path=self.db_path,
        )
        insert_reading(
            sid,
            {
                "timestamp_ms": 100,
                "voltage_v": 12.0,
                "current_a": None,
                "rpm": None,
                "state": "insufficient_sensors",
            },
            path=self.db_path,
        )
        insert_reading(
            sid,
            {
                "timestamp_ms": None,
                "voltage_v": 11.9,
                "state": "insufficient_sensors",
            },
            path=self.db_path,
        )

        rows = query_readings(sid, path=self.db_path)
        self.assertEqual(len(rows), 3)
        self.assertEqual([r["timestamp_ms"] for r in rows], [100, 300, None])

        # Nulls must stay None, never 0
        self.assertIsNone(rows[0]["current_a"])
        self.assertIsNone(rows[0]["rpm"])
        self.assertIsNone(rows[0]["vibration_magnitude_g"])

        # since_ms filter
        recent = query_readings(sid, since_ms=100, path=self.db_path)
        self.assertEqual(len(recent), 1)
        self.assertEqual(recent[0]["timestamp_ms"], 300)

    def test_concurrent_writer_and_reader_wal(self) -> None:
        init_db(self.db_path)
        sid = start_session("motor-concurrent", path=self.db_path)
        errors: list[Exception] = []

        def writer() -> None:
            try:
                for i in range(60):
                    insert_reading(
                        sid,
                        {
                            "timestamp_ms": i * 100,
                            "voltage_v": 12.0,
                            "current_a": 1.1,
                            "rpm": 1200.0,
                            "vibration_magnitude_g": 0.15,
                            "state": "ok",
                        },
                        path=self.db_path,
                    )
            except Exception as exc:
                errors.append(exc)

        def reader() -> None:
            try:
                for _ in range(40):
                    res = query_readings(sid, path=self.db_path)
                    # Verify monotonic ordering on returned snapshot
                    ts_list = [r["timestamp_ms"] for r in res]
                    self.assertEqual(ts_list, sorted(ts_list))
            except Exception as exc:
                errors.append(exc)

        t_w = threading.Thread(target=writer)
        t_r = threading.Thread(target=reader)
        t_w.start()
        t_r.start()
        t_w.join()
        t_r.join()

        self.assertEqual(errors, [])
        final_rows = query_readings(sid, path=self.db_path)
        self.assertEqual(len(final_rows), 60)

    def test_parse_frame_malformed_and_missing_sensors(self) -> None:
        self.assertIsNone(parse_frame(b""))
        self.assertIsNone(parse_frame(b"{bad json"))
        self.assertIsNone(parse_frame("[1, 2, 3]"))

        # Computes vibration_magnitude_g from raw axes when omitted
        full = parse_frame(
            json.dumps(
                {
                    "timestamp_ms": 500,
                    "voltage_v": 12.1,
                    "current_a": 1.2,
                    "power_w": 14.52,
                    "rpm": 1180,
                    "vibration_ax": 0.3,
                    "vibration_ay": 0.4,
                    "vibration_az": 0.0,
                }
            )
        )
        self.assertIsNotNone(full)
        self.assertEqual(full["state"], "ok")
        self.assertAlmostEqual(full["vibration_magnitude_g"], ((0.09 + 0.16) / 3.0) ** 0.5, places=6)

        # Missing rpm or vibration -> fields NULL and state NOT "ok"
        missing_rpm = parse_frame(
            json.dumps(
                {
                    "timestamp_ms": 600,
                    "voltage_v": 12.0,
                    "current_a": 1.0,
                    "vibration_ax": 0.1,
                    "vibration_ay": 0.1,
                    "vibration_az": 0.1,
                }
            )
        )
        self.assertIsNotNone(missing_rpm)
        self.assertIsNone(missing_rpm["rpm"])
        self.assertNotEqual(missing_rpm["state"], "ok")
        self.assertEqual(missing_rpm["state"], "insufficient_sensors")

        missing_vib = parse_frame(
            json.dumps({"timestamp_ms": 700, "voltage_v": 12.0, "current_a": 1.0, "rpm": 1200})
        )
        self.assertIsNotNone(missing_vib)
        self.assertIsNone(missing_vib["vibration_magnitude_g"])
        self.assertNotEqual(missing_vib["state"], "ok")

    def test_logger_reconnect_and_drop_counter(self) -> None:
        valid_1 = (
            json.dumps(
                {
                    "timestamp_ms": 1000,
                    "voltage_v": 12.0,
                    "current_a": 1.2,
                    "power_w": 14.4,
                    "rpm": 1200,
                    "vibration_ax": 0.1,
                    "vibration_ay": 0.1,
                    "vibration_az": 0.1,
                }
            )
            + "\n"
        ).encode("utf-8")
        malformed = b"{not_valid_json\n"
        valid_2 = (
            json.dumps(
                {
                    "timestamp_ms": 1100,
                    "voltage_v": 12.1,
                    "current_a": 1.3,
                    "rpm": None,
                }
            )
            + "\n"
        ).encode("utf-8")

        mock_port = _FlakySerial([valid_1, malformed, valid_2], fail_on_read_idx=1)
        sleep_calls: list[float] = []

        logger = LiveSerialLogger(
            port="COM99",
            motor_id="motor-test",
            db_path=self.db_path,
            log_file=self.log_path,
            base_backoff_s=0.1,
            max_backoff_s=0.4,
            serial_factory=lambda **kwargs: mock_port,
            sleep_fn=lambda sec: sleep_calls.append(sec),
        )

        sid = logger.run(max_iterations=5)
        self.assertEqual(logger.valid_frames_count, 2)
        self.assertEqual(logger.dropped_lines_count, 1)
        self.assertEqual(logger.reconnect_count, 1)
        self.assertEqual(sleep_calls, [0.1])

        rows = query_readings(sid, path=self.db_path)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["state"], "ok")
        self.assertIsNone(rows[1]["rpm"])
        self.assertNotEqual(rows[1]["state"], "ok")

        log_text = self.log_path.read_text(encoding="utf-8")
        logger.close()
        self.assertIn("Session started", log_text)
        self.assertIn("Serial read dropped", log_text)
        self.assertIn("Malformed/dropped serial line", log_text)
        self.assertIn("Session ended", log_text)


if __name__ == "__main__":
    unittest.main()
