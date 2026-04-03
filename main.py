"""
Main entry point for the IoT Anomaly Detection System.
Orchestrates data collection, model training, and anomaly detection.
"""
import csv
import os
import time
import threading
import webbrowser
from datetime import datetime, timedelta, timezone

import config
from model_manager import ModelManager
from anomaly_detector import AnomalyDetector


def count_csv_data(csv_file):
    """Safely count rows in the CSV data file."""
    if not os.path.exists(csv_file):
        return 0
    try:
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)  # skip header
            count = 0
            for row in reader:
                if row and len(row) >= 4 and row[0].strip():
                    count += 1
            return count
    except Exception as e:
        print(f"CSV row count error: {e}")
        return 0


def get_data_source():
    """Return the appropriate data source based on RUN_MODE."""
    if config.RUN_MODE == "live":
        from influxdb_manager import InfluxDBManager
        return InfluxDBManager()
    else:
        from demo_data_generator import DemoDataGenerator
        return DemoDataGenerator()


def main():
    csv_file = config.CSV_FILE
    fieldnames = ["timestamp", "device_name", "sensor_name", "temperature"]
    dashboard_url = f"http://localhost:{config.WEB_PORT}"

    # Create CSV file with header if it doesn't exist
    if not os.path.exists(csv_file):
        try:
            with open(csv_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
        except Exception as e:
            print(f"CSV file creation error: {e}")
            return

    print(f"Start time: {datetime.now().isoformat()}")
    print(f"Mode: {config.RUN_MODE.upper()}")
    print("Anomaly detection system starting...")
    print("Press Ctrl+C to stop")
    if config.WEB_PORT != config.REQUESTED_WEB_PORT:
        print(
            f"⚠️ Port {config.REQUESTED_WEB_PORT} is busy. "
            f"Using port {config.WEB_PORT} instead."
        )

    # Initialize components
    model_manager = ModelManager()
    anomaly_detector = AnomalyDetector()

    # Check existing data count
    existing_data_count = count_csv_data(csv_file)
    print(f"📊 Current data count: {existing_data_count} "
          f"(model training starts at {config.MIN_DATA_FOR_TRAINING} data points)")

    # Initialize model management
    model_manager.check_and_manage_models(csv_file)

    # Per-sensor real data counters
    sensor_real_data_counters = {}

    # Start web dashboard
    print("\n🌐 Starting Web Dashboard...")

    def start_web_dashboard():
        try:
            from web_server import app
            app.run(
                debug=False,
                host=config.WEB_HOST,
                port=config.WEB_PORT,
                use_reloader=False,
            )
        except Exception as e:
            print(f"⚠️ Web Dashboard failed to start: {e}")

    web_thread = threading.Thread(target=start_web_dashboard, daemon=True)
    web_thread.start()
    time.sleep(3)

    # Auto-open browser
    def open_browser():
        time.sleep(1)
        try:
            print("🌐 Opening browser...")
            webbrowser.open(dashboard_url)
            print(f"✅ Web Dashboard opened: {dashboard_url}")
        except Exception as e:
            print(f"⚠️ Could not open browser: {e}")
            print(f"🔗 Open manually: {dashboard_url}")

    browser_thread = threading.Thread(target=open_browser, daemon=True)
    browser_thread.start()
    print(f"✅ Web Dashboard started: {dashboard_url}")

    # Connect to data source
    try:
        data_source = get_data_source()
        sensor_device_pairs = data_source.get_active_devices()
    except Exception as e:
        print(f"❌ Data source connection error: {e}")
        return

    if not sensor_device_pairs:
        print("❌ No active sensors found!")
        return

    print(f"✅ Found {len(sensor_device_pairs)} active sensor(s).")
    print("Active sensors:")
    for sensor_name, device_name in sensor_device_pairs:
        print(f"  - {sensor_name} (Device: {device_name})")
        model_manager.register_sensor(sensor_name)

    while True:
        total_data_count = count_csv_data(csv_file)

        if total_data_count >= config.MAX_DATA_POINTS:
            print(f"✅ {config.MAX_DATA_POINTS} data points reached! System stopped.")
            break

        if total_data_count < config.MIN_DATA_FOR_TRAINING:
            print(f"⏳ Waiting for model training... "
                  f"({total_data_count}/{config.MIN_DATA_FOR_TRAINING})")

        # Check and manage models
        model_manager.check_and_manage_models(csv_file)

        for sensor_name, device_name in sensor_device_pairs:
            if sensor_name not in sensor_real_data_counters:
                sensor_real_data_counters[sensor_name] = 0

            try:
                end_time = datetime.now(timezone.utc)
                start_time = end_time - timedelta(seconds=180)
                records = data_source.read(
                    device_name,
                    sensor_name,
                    start_time.isoformat(),
                    end_time.isoformat(),
                )
            except Exception as e:
                print(f"❌ {sensor_name} data read error: {e}")
                continue

            if records:
                latest_record = records[-1]
                temperature = latest_record["temperature"]
                timestamp_str = latest_record["timestamp"]

                print(f"{sensor_name}: {temperature}°C (Last: {timestamp_str})")

                if total_data_count == config.MIN_DATA_FOR_TRAINING:
                    print("🎯 Training threshold reached! Model training starting...")

                data_point = {
                    "timestamp": timestamp_str,
                    "device_name": device_name,
                    "sensor_name": sensor_name,
                    "temperature": temperature,
                }

                try:
                    with open(csv_file, "a", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(f, fieldnames=fieldnames)
                        writer.writerow(data_point)
                except Exception as e:
                    print(f"❌ CSV write error: {e}")
                    continue

                current_data_count = count_csv_data(csv_file)

                try:
                    anomaly_detector.detect_anomaly(
                        sensor_name,
                        temperature,
                        timestamp_str,
                        model_manager,
                        current_data_count,
                        is_synthetic=False,
                    )
                except Exception as e:
                    print(f"❌ Anomaly detection error: {e}")
            else:
                print(f"❌ {sensor_name} — NO DATA (0 records)")

        time.sleep(config.POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as e:
        print(f"Program error: {e}")
    finally:
        print("Shutting down...")