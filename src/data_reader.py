
import argparse
import json
import math
import time

from datetime import datetime

import serial

from src.config import (
    SENSOR_FIELDS,
    SERIAL_PORT,
    SERIAL_BAUDRATE,
    SERIAL_TIMEOUT
)


def parse_serial_line(line):
    """
    Convert one JSON serial line into a validated
    motor sensor reading.
    """

    if isinstance(line, bytes):
        line = line.decode("utf-8", errors="replace")

    line = line.strip()

    if not line:
        return None

    try:
        payload = json.loads(line)

    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON received: {exc}"
        )

    if not isinstance(payload, dict):
        raise ValueError(
            "JSON record must be an object."
        )

    # Check required sensor fields
    missing = [
        field for field in SENSOR_FIELDS
        if field not in payload
    ]

    if missing:
        raise ValueError(
            f"Missing sensor fields: {missing}"
        )

    # Add timestamp if hardware does not provide one
    timestamp = payload.get("timestamp")

    if not timestamp:
        timestamp = (
            datetime.now()
            .astimezone()
            .isoformat()
        )

    # Validate numeric sensor readings
    reading = {
        "timestamp": str(timestamp)
    }

    for field in SENSOR_FIELDS:

        try:
            value = float(payload[field])

        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid numeric value: {field}"
            )

        if not math.isfinite(value):
            raise ValueError(
                f"Non-finite sensor value: {field}"
            )

        reading[field] = value

    return reading


def open_serial_connection(port=None):
    """
    Connect to ESP32 using USB Serial.
    """

    selected_port = port or SERIAL_PORT

    if not selected_port:
        raise ValueError(
            "COM port not configured. "
            "Provide --port COM3 or update config.py."
        )

    try:
        connection = serial.Serial(
            port=selected_port,
            baudrate=SERIAL_BAUDRATE,
            timeout=SERIAL_TIMEOUT
        )

        print(f"Connected to ESP32: {selected_port}")
        print(f"Baud rate: {SERIAL_BAUDRATE}")

        # Allow ESP32 to initialise after serial connection
        time.sleep(2)

        return connection

    except serial.SerialException as exc:
        raise RuntimeError(
            f"Could not connect to {selected_port}: {exc}"
        ) from exc


def read_serial_record(connection):
    """
    Read one JSON record from the serial connection.
    """

    raw_line = connection.readline()

    if not raw_line:
        return None

    return parse_serial_line(raw_line)


def stream_serial_records(connection):
    """
    Continuously receive valid motor readings.

    Malformed records are skipped rather than
    terminating the entire data stream.
    """

    while connection.is_open:

        try:
            reading = read_serial_record(connection)

            if reading is not None:
                yield reading

        except ValueError as exc:
            print(f"Invalid sensor record skipped: {exc}")


def run_serial_reader(port=None):
    """
    Start continuous ESP32 data reception.
    """

    connection = open_serial_connection(port)

    try:
        print("\nReceiving motor sensor data...")
        print("Press Ctrl+C to stop.\n")

        for reading in stream_serial_records(connection):
            print(json.dumps(reading, indent=2))

    except KeyboardInterrupt:
        print("\nSerial reading stopped.")

    finally:
        if connection.is_open:
            connection.close()

        print("Serial connection closed.")


def run_parser_test():
    """
    Test the JSON parser without physical hardware.
    """

    print("MOTORGUARD AI - DATA READER TEST")

    sample_json = json.dumps({
        "timestamp": datetime.now().astimezone().isoformat(),
        "rpm": 1200,
        "vibration_rms_g": 0.15,
        "temperature_c": 38,
        "voltage_v": 12,
        "current_a": 1.2
    })

    reading = parse_serial_line(sample_json)

    assert reading is not None
    assert reading["rpm"] == 1200.0
    assert reading["vibration_rms_g"] == 0.15
    assert reading["temperature_c"] == 38.0

    print("\nJSON parsing successful!")
    print("\nValidated sensor reading:")

    print(json.dumps(reading, indent=2))

    # Test invalid JSON
    try:
        parse_serial_line("{invalid json}")

    except ValueError:
        print("\nInvalid JSON correctly rejected.")

    # Test missing fields
    try:
        parse_serial_line('{"rpm": 1200}')

    except ValueError:
        print("Missing sensor fields correctly rejected.")

    print("\nDATA READER TEST PASSED!")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="MotorGuard AI ESP32 Data Reader"
    )

    parser.add_argument(
        "--port",
        default=None,
        help="ESP32 serial port, e.g. COM3"
    )

    args = parser.parse_args()

    if args.port:
        run_serial_reader(args.port)

    else:
        run_parser_test()
