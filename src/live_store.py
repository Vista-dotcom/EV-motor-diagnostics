"""Thread-safe SQLite (WAL) store for live ESP32 motor telemetry sessions and readings."""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import LIVE_DB_PATH

VALID_STATES = ("ok", "insufficient_sensors", "disconnected")

NUMERIC_READING_FIELDS = (
    "voltage_v",
    "current_a",
    "power_w",
    "rpm",
    "vibration_ax",
    "vibration_ay",
    "vibration_az",
    "vibration_magnitude_g",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect(db_path: str | Path = LIVE_DB_PATH) -> sqlite3.Connection:
    """Open a short-lived, thread-local SQLite connection configured for WAL mode."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    return conn


def init_db(path: str | Path = LIVE_DB_PATH) -> Path:
    """Create sessions and readings tables and indices if missing (idempotent)."""
    db_path = Path(path)
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    motor_id TEXT NOT NULL,
                    notes TEXT,
                    start_time_utc TEXT NOT NULL,
                    end_time_utc TEXT
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS readings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    timestamp_ms INTEGER,
                    voltage_v REAL,
                    current_a REAL,
                    power_w REAL,
                    rpm REAL,
                    vibration_ax REAL,
                    vibration_ay REAL,
                    vibration_az REAL,
                    vibration_magnitude_g REAL,
                    sensor_status TEXT,
                    state TEXT NOT NULL CHECK (state IN ('ok', 'insufficient_sensors', 'disconnected')),
                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_readings_session_ts
                ON readings(session_id, timestamp_ms);
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_readings_session_id
                ON readings(session_id, id);
                """
            )
    return db_path


def start_session(
    motor_id: str,
    notes: str = "",
    path: str | Path = LIVE_DB_PATH,
) -> int:
    """Start a new live telemetry session and return its session_id."""
    if not motor_id or not str(motor_id).strip():
        raise ValueError("motor_id must be a non-empty string.")
    init_db(path)
    now_utc = _utc_now_iso()
    with closing(_connect(path)) as conn:
        with conn:
            cur = conn.execute(
                """
                INSERT INTO sessions (motor_id, notes, start_time_utc, end_time_utc)
                VALUES (?, ?, ?, NULL);
                """,
                (str(motor_id).strip(), notes or None, now_utc),
            )
            return int(cur.lastrowid)


def end_session(session_id: int, path: str | Path = LIVE_DB_PATH) -> bool:
    """Record end_time_utc for an open session; no-op if already ended."""
    now_utc = _utc_now_iso()
    with closing(_connect(path)) as conn:
        with conn:
            cur = conn.execute(
                """
                UPDATE sessions
                SET end_time_utc = ?
                WHERE id = ? AND end_time_utc IS NULL;
                """,
                (now_utc, int(session_id)),
            )
            return cur.rowcount > 0


def _to_optional_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _to_optional_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return int(num)


def insert_reading(
    session_id: int,
    reading_dict: dict[str, Any],
    path: str | Path = LIVE_DB_PATH,
) -> int:
    """Insert one telemetry frame row, preserving NULL for any missing sensor values."""
    if not isinstance(reading_dict, dict):
        raise TypeError("reading_dict must be a dictionary.")

    state = str(reading_dict.get("state") or "insufficient_sensors")
    if state not in VALID_STATES:
        raise ValueError(f"Invalid state '{state}'. Expected one of {VALID_STATES}.")

    timestamp_utc = str(reading_dict.get("timestamp_utc") or _utc_now_iso())
    timestamp_ms = _to_optional_int(reading_dict.get("timestamp_ms"))

    sensor_status_raw = reading_dict.get("sensor_status")
    if sensor_status_raw is None:
        sensor_status_json = None
    elif isinstance(sensor_status_raw, str):
        sensor_status_json = sensor_status_raw
    else:
        sensor_status_json = json.dumps(sensor_status_raw, sort_keys=True)

    numeric_vals = {
        field: _to_optional_float(reading_dict.get(field))
        for field in NUMERIC_READING_FIELDS
    }

    with closing(_connect(path)) as conn:
        with conn:
            cur = conn.execute(
                """
                INSERT INTO readings (
                    session_id, timestamp_utc, timestamp_ms,
                    voltage_v, current_a, power_w, rpm,
                    vibration_ax, vibration_ay, vibration_az, vibration_magnitude_g,
                    sensor_status, state
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    int(session_id),
                    timestamp_utc,
                    timestamp_ms,
                    numeric_vals["voltage_v"],
                    numeric_vals["current_a"],
                    numeric_vals["power_w"],
                    numeric_vals["rpm"],
                    numeric_vals["vibration_ax"],
                    numeric_vals["vibration_ay"],
                    numeric_vals["vibration_az"],
                    numeric_vals["vibration_magnitude_g"],
                    sensor_status_json,
                    state,
                ),
            )
            return int(cur.lastrowid)


def query_readings(
    session_id: int,
    since_ms: int | None = None,
    limit: int | None = None,
    path: str | Path = LIVE_DB_PATH,
) -> list[dict[str, Any]]:
    """
    Query readings for a session ordered by timestamp_ms ascending (fallback to id).
    """
    sql = [
        "SELECT id, session_id, timestamp_utc, timestamp_ms,",
        "       voltage_v, current_a, power_w, rpm,",
        "       vibration_ax, vibration_ay, vibration_az, vibration_magnitude_g,",
        "       sensor_status, state",
        "FROM readings",
        "WHERE session_id = ?",
    ]
    params: list[Any] = [int(session_id)]

    if since_ms is not None:
        sql.append("AND timestamp_ms IS NOT NULL AND timestamp_ms > ?")
        params.append(int(since_ms))

    sql.append(
        "ORDER BY CASE WHEN timestamp_ms IS NULL THEN 1 ELSE 0 END ASC, timestamp_ms ASC, id ASC"
    )

    if limit is not None:
        sql.append("LIMIT ?")
        params.append(int(limit))

    query_str = "\n".join(sql) + ";"

    with closing(_connect(path)) as conn:
        rows = conn.execute(query_str, params).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        if item["sensor_status"] is not None:
            try:
                item["sensor_status"] = json.loads(item["sensor_status"])
            except json.JSONDecodeError:
                pass
        results.append(item)
    return results
