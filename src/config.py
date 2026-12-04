
from pathlib import Path

# ==========================================
# MOTORGUARD AI - CENTRAL CONFIGURATION
# ==========================================

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"

# Create directories if they do not exist
for directory in (DATA_DIR, MODELS_DIR, ASSETS_DIR):
    directory.mkdir(parents=True, exist_ok=True)


# ==========================================
# SENSOR CONFIGURATION
# ==========================================

SENSORS = {
    "rpm": {
        "name": "Motor Speed",
        "unit": "RPM",
        "description": "Motor revolutions per minute"
    },
    "vibration_rms_g": {
        "name": "Vibration",
        "unit": "g",
        "description": "RMS acceleration vibration"
    },
    "temperature_c": {
        "name": "Temperature",
        "unit": "°C",
        "description": "Motor temperature"
    },
    "voltage_v": {
        "name": "Voltage",
        "unit": "V",
        "description": "Motor supply voltage"
    },
    "current_a": {
        "name": "Current",
        "unit": "A",
        "description": "Motor current consumption"
    }
}

SENSOR_FIELDS = list(SENSORS.keys())

REQUIRED_FIELDS = [
    "timestamp",
    *SENSOR_FIELDS
]


# ==========================================
# SERIAL COMMUNICATION CONFIGURATION
# ==========================================

SERIAL_PORT = None
SERIAL_BAUDRATE = 115200
SERIAL_TIMEOUT = 1

# Port will be selected when Team A provides
# the actual ESP32 connection details.


# ==========================================
# SIMULATION CONFIGURATION
# ==========================================

SIMULATION_MODE = True

RANDOM_SEED = 42

SIMULATION_SAMPLE_COUNT = 500

HEALTHY_BASELINE = {
    "rpm": 1200,
    "vibration_rms_g": 0.15,
    "temperature_c": 38.0,
    "voltage_v": 12.0,
    "current_a": 1.2
}


# ==========================================
# DEMONSTRATION ALERT THRESHOLDS
# ==========================================

# These are temporary demonstration values,
# NOT validated EV motor safety limits.

DEMO_THRESHOLDS = {
    "rpm_min": 800,
    "vibration_max_g": 0.40,
    "temperature_max_c": 65,
    "voltage_min_v": 10.0,
    "voltage_max_v": 14.0,
    "current_max_a": 2.3
}


# ==========================================
# DATA STORAGE PATHS
# ==========================================

HEALTHY_DATA_FILE = DATA_DIR / "healthy_data.csv"

MOTOR_READINGS_FILE = DATA_DIR / "motor_readings.csv"

ANOMALY_LOG_FILE = DATA_DIR / "anomaly_logs.csv"

LIVE_DIR = DATA_DIR / "live"

LIVE_DB_PATH = LIVE_DIR / "motorguard.db"

LIVE_LOG_FILE = LIVE_DIR / "live_logger.log"


# ==========================================
# MACHINE LEARNING CONFIGURATION
# ==========================================

MODEL_FILE = MODELS_DIR / "anomaly_model.pkl"

SCALER_FILE = MODELS_DIR / "scaler.pkl"

MODEL_V2_FILE = MODELS_DIR / "anomaly_model_v2.pkl"

SCALER_V2_FILE = MODELS_DIR / "scaler_v2.pkl"

USE_LIVE_MODEL = False

ANOMALY_CONTAMINATION = 0.005

# Live 4-sensor feature set (no temperature_c, no humidity, no power_w)
LIVE_SENSOR_FIELDS = [
    "voltage_v",
    "current_a",
    "rpm",
    "vibration_rms_g",
]

LIVE_FEATURE_WINDOW = 10

LIVE_FEATURE_COLUMNS = (
    list(LIVE_SENSOR_FIELDS)
    + [
        f"{sensor}_rolling_mean_{LIVE_FEATURE_WINDOW}"
        for sensor in LIVE_SENSOR_FIELDS
    ]
    + [
        f"{sensor}_rolling_std_{LIVE_FEATURE_WINDOW}"
        for sensor in LIVE_SENSOR_FIELDS
    ]
)


# ==========================================
# CSV COLUMN DEFINITIONS
# ==========================================

MOTOR_CSV_COLUMNS = REQUIRED_FIELDS

ANOMALY_CSV_COLUMNS = [
    "timestamp",
    "status",
    "anomaly_score",
    "reason",
    "recommendation"
]


print("MotorGuard AI configuration loaded successfully.")
