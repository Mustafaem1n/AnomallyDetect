"""
Configuration module for IoT Anomaly Detection System.
Loads settings from environment variables or .env file.
"""
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed, rely on environment variables

# ─── Run Mode ────────────────────────────────────────────────
# Set to "demo" to run without InfluxDB (generates synthetic data)
# Set to "live" to connect to a real InfluxDB instance
RUN_MODE = os.getenv("RUN_MODE", "demo")

# ─── InfluxDB Configuration (only used in "live" mode) ──────
INFLUXDB_URL = os.getenv("INFLUXDB_URL", "http://localhost:8086")
INFLUXDB_TOKEN = os.getenv("INFLUXDB_TOKEN", "")
INFLUXDB_ORG = os.getenv("INFLUXDB_ORG", "")
INFLUXDB_BUCKET = os.getenv("INFLUXDB_BUCKET", "sensor_data")
INFLUXDB_MEASUREMENT = os.getenv("INFLUXDB_MEASUREMENT", "sensor_readings")

# ─── Data Collection Settings ───────────────────────────────
# How many temperature values arrive per polling interval per sensor
READINGS_PER_POLL = int(os.getenv("READINGS_PER_POLL", "1"))

# Minimum data points before model training begins
MIN_DATA_FOR_TRAINING = int(os.getenv("MIN_DATA_FOR_TRAINING", "1440"))

# Maximum data points before system stops collecting
MAX_DATA_POINTS = int(os.getenv("MAX_DATA_POINTS", "21600"))

# Polling interval in seconds (how often to fetch new data)
POLL_INTERVAL_SECONDS = int(os.getenv("POLL_INTERVAL_SECONDS", "60"))

# ─── Web Server Settings ────────────────────────────────────
WEB_HOST = os.getenv("WEB_HOST", "0.0.0.0")
REQUESTED_WEB_PORT = int(os.getenv("WEB_PORT", "5050"))
WEB_PORT = REQUESTED_WEB_PORT

# ─── Demo Mode Settings ─────────────────────────────────────
# Number of simulated sensors in demo mode
DEMO_SENSOR_COUNT = int(os.getenv("DEMO_SENSOR_COUNT", "4"))

# Number of simulated devices in demo mode
DEMO_DEVICE_COUNT = int(os.getenv("DEMO_DEVICE_COUNT", "2"))

# Base temperature range for demo data (Celsius)
DEMO_TEMP_MIN = float(os.getenv("DEMO_TEMP_MIN", "18.0"))
DEMO_TEMP_MAX = float(os.getenv("DEMO_TEMP_MAX", "32.0"))

# Probability of anomaly injection in demo mode (0.0 to 1.0)
DEMO_ANOMALY_PROBABILITY = float(os.getenv("DEMO_ANOMALY_PROBABILITY", "0.05"))

# ─── Model Settings ─────────────────────────────────────────
# Isolation Forest contamination parameter
CONTAMINATION = float(os.getenv("CONTAMINATION", "0.05"))

# Number of estimators for Isolation Forest
N_ESTIMATORS = int(os.getenv("N_ESTIMATORS", "100"))

# Z-Score threshold for anomaly detection
Z_SCORE_THRESHOLD = float(os.getenv("Z_SCORE_THRESHOLD", "3.0"))

# ─── Timezone Settings ──────────────────────────────────────
# UTC offset for local time calculations (e.g., 3 for UTC+3)
UTC_OFFSET_HOURS = int(os.getenv("UTC_OFFSET_HOURS", "3"))

# Day time range (hours in local time)
DAY_START_HOUR = int(os.getenv("DAY_START_HOUR", "6"))
DAY_END_HOUR = int(os.getenv("DAY_END_HOUR", "19"))

# ─── File Paths ──────────────────────────────────────────────
CSV_FILE = os.getenv("CSV_FILE", "sensor_data.csv")
ANOMALY_RESULTS_FILE = os.getenv("ANOMALY_RESULTS_FILE", "anomaly_results.json")
MODELS_DIR = os.getenv("MODELS_DIR", "models")
