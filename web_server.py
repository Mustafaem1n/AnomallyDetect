"""
Web server for real-time IoT sensor monitoring dashboard with Chart.js.
"""
import json
import csv
import threading
import time
import re
from datetime import datetime
from flask import Flask, render_template, jsonify, request
from collections import defaultdict, deque
import os

import config


class TemperatureMonitor:
    def __init__(self, csv_file=None):
        self.csv_file = csv_file or config.CSV_FILE
        self.sensor_averages = {}
        self.sensor_last_6 = defaultdict(lambda: deque(maxlen=6))
        self.all_sensors_last_3 = defaultdict(lambda: deque(maxlen=3))
        self.anomaly_status = {}
        self.last_processed_line = 0
        self.lock = threading.Lock()
        self.console_output = deque(maxlen=1000)

    def get_total_data_count(self):
        """Return total row count in the CSV."""
        if not os.path.exists(self.csv_file):
            return 0
        try:
            with open(self.csv_file, "r", encoding="utf-8") as f:
                lines = f.readlines()
            return max(0, len(lines) - 1)
        except Exception as e:
            print(f"Data count error: {e}")
            return 0

    def parse_anomaly_from_json(self, sensor_name, temperature, timestamp_str):
        """Read real anomaly results from JSON file."""
        data_count = self.get_total_data_count()
        if data_count <= 30:
            return False

        try:
            anomaly_file = config.ANOMALY_RESULTS_FILE
            if os.path.exists(anomaly_file):
                try:
                    with open(anomaly_file, "r", encoding="utf-8") as f:
                        results = json.load(f)
                except (json.JSONDecodeError, FileNotFoundError):
                    return False

                if sensor_name in results:
                    sensor_results = results[sensor_name]
                    if sensor_results:
                        for result in reversed(sensor_results[-10:]):
                            if abs(result.get("temperature", 0) - temperature) < 0.5:
                                return bool(result.get("is_anomaly", False))
                        return bool(sensor_results[-1].get("is_anomaly", False))
        except Exception as e:
            print(f"Anomaly result read error: {e}")
        return False

    def process_csv_data(self):
        """Process CSV data and update internal state."""
        if not os.path.exists(self.csv_file):
            return

        try:
            with open(self.csv_file, "r", encoding="utf-8") as f:
                lines = f.readlines()

            data_lines = lines[1:]
            new_lines = data_lines[self.last_processed_line:]

            with self.lock:
                for line in new_lines:
                    if line.strip():
                        parts = line.strip().split(",")
                        if len(parts) >= 4:
                            timestamp = parts[0]
                            sensor_name = parts[2]
                            temperature = float(parts[3])

                            # Running average
                            if sensor_name not in self.sensor_averages:
                                self.sensor_averages[sensor_name] = {
                                    "sum": temperature,
                                    "count": 1,
                                    "avg": temperature,
                                }
                            else:
                                self.sensor_averages[sensor_name]["sum"] += temperature
                                self.sensor_averages[sensor_name]["count"] += 1
                                self.sensor_averages[sensor_name]["avg"] = (
                                    self.sensor_averages[sensor_name]["sum"]
                                    / self.sensor_averages[sensor_name]["count"]
                                )

                            is_anomaly = self.parse_anomaly_from_json(
                                sensor_name, temperature, timestamp
                            )

                            entry = {
                                "timestamp": timestamp,
                                "temperature": temperature,
                                "is_anomaly": is_anomaly,
                            }
                            self.sensor_last_6[sensor_name].append(entry)
                            self.all_sensors_last_3[sensor_name].append(entry)

                self.last_processed_line = len(data_lines)
        except Exception as e:
            print(f"CSV processing error: {e}")

    # ── Data Accessors ───────────────────────────────────────

    def get_averages_data(self):
        with self.lock:
            return {s: d["avg"] for s, d in self.sensor_averages.items()}

    def get_current_general_average(self):
        with self.lock:
            if not self.sensor_averages:
                return 0.0
            temps = []
            for name in self.sensor_averages:
                if self.sensor_last_6[name]:
                    temps.append(list(self.sensor_last_6[name])[-1]["temperature"])
            return round(sum(temps) / len(temps), 2) if temps else 0.0

    def get_last_6_data(self, sensor_name):
        with self.lock:
            return list(self.sensor_last_6[sensor_name])

    def get_all_sensors_last_3(self):
        with self.lock:
            return {name: list(vals) for name, vals in self.all_sensors_last_3.items()}

    def get_available_sensors(self):
        with self.lock:
            return list(self.sensor_averages.keys())

    def get_available_devices(self):
        with self.lock:
            devices = set()
            for sensor_name in self.sensor_averages:
                parts = sensor_name.rsplit("_sensor_", 1)
                if len(parts) == 2:
                    devices.add(parts[0])
                else:
                    device = "_".join(sensor_name.split("_")[:-1])
                    devices.add(device)
            return list(devices)

    def get_device_sensor_averages(self, device_name):
        with self.lock:
            result = {}
            for sensor_name, data in self.sensor_averages.items():
                if sensor_name.startswith(device_name + "_"):
                    result[sensor_name] = data["avg"]
            return result

    def get_device_current_average(self, device_name):
        with self.lock:
            temps = []
            for sensor_name in self.sensor_averages:
                if sensor_name.startswith(device_name + "_"):
                    if self.sensor_last_6[sensor_name]:
                        temps.append(
                            list(self.sensor_last_6[sensor_name])[-1]["temperature"]
                        )
            return round(sum(temps) / len(temps), 2) if temps else 0.0

    def get_device_time_range_average(self, device_name, start_time, end_time):
        if not os.path.exists(self.csv_file):
            return 0.0
        try:
            with open(self.csv_file, "r", encoding="utf-8") as f:
                lines = f.readlines()
            data_lines = lines[1:]
            temps = []
            start_dt = datetime.fromisoformat(start_time.replace("Z", "+00:00"))
            end_dt = datetime.fromisoformat(end_time.replace("Z", "+00:00"))

            for line in data_lines:
                if line.strip():
                    parts = line.strip().split(",")
                    if len(parts) >= 4:
                        sensor_name = parts[2]
                        temperature = float(parts[3])
                        if not sensor_name.startswith(device_name + "_"):
                            continue
                        try:
                            record_dt = datetime.fromisoformat(
                                parts[0].replace("Z", "+00:00")
                            )
                            if start_dt <= record_dt <= end_dt:
                                temps.append(temperature)
                        except:
                            continue
            return round(sum(temps) / len(temps), 2) if temps else 0.0
        except Exception as e:
            print(f"Device time-range average error: {e}")
            return 0.0

    def get_time_range_average(self, start_time, end_time):
        if not os.path.exists(self.csv_file):
            return 0.0
        try:
            with open(self.csv_file, "r", encoding="utf-8") as f:
                lines = f.readlines()
            data_lines = lines[1:]
            temps = []
            start_dt = datetime.fromisoformat(start_time.replace("Z", "+00:00"))
            end_dt = datetime.fromisoformat(end_time.replace("Z", "+00:00"))

            for line in data_lines:
                if line.strip():
                    parts = line.strip().split(",")
                    if len(parts) >= 4:
                        try:
                            record_dt = datetime.fromisoformat(
                                parts[0].replace("Z", "+00:00")
                            )
                            if start_dt <= record_dt <= end_dt:
                                temps.append(float(parts[3]))
                        except:
                            continue
            return round(sum(temps) / len(temps), 2) if temps else 0.0
        except Exception as e:
            print(f"Time-range average error: {e}")
            return 0.0


# ─── Flask Application ──────────────────────────────────────

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True
monitor = TemperatureMonitor()


def background_monitor():
    """Background thread: poll CSV every 5 seconds."""
    while True:
        monitor.process_csv_data()
        time.sleep(5)


monitor_thread = threading.Thread(target=background_monitor, daemon=True)
monitor_thread.start()


@app.route("/")
def index():
    return render_template("dashboard.html")


@app.route("/api/averages")
def api_averages():
    return jsonify(monitor.get_averages_data())


@app.route("/api/general-average")
def api_general_average():
    return jsonify({"general_average": monitor.get_current_general_average()})


@app.route("/api/time-range-average")
def api_time_range_average():
    start = request.args.get("start")
    end = request.args.get("end")
    if not start or not end:
        return jsonify({"error": "start and end parameters required"}), 400
    avg = monitor.get_time_range_average(start, end)
    return jsonify({"time_range_average": avg, "start": start, "end": end})


@app.route("/api/last6/<sensor_name>")
def api_last_6(sensor_name):
    return jsonify(monitor.get_last_6_data(sensor_name))


@app.route("/api/last3")
def api_last_3():
    return jsonify(monitor.get_all_sensors_last_3())


@app.route("/api/devices")
def api_devices():
    return jsonify(monitor.get_available_devices())


@app.route("/api/device-average/<device_name>")
def api_device_average(device_name):
    start = request.args.get("start")
    end = request.args.get("end")
    if start and end:
        avg = monitor.get_device_time_range_average(device_name, start, end)
    else:
        avg = monitor.get_device_current_average(device_name)
    return jsonify(
        {"device_name": device_name, "average": avg, "start": start, "end": end}
    )


@app.route("/api/sensors")
def api_sensors():
    return jsonify(monitor.get_available_sensors())


@app.route("/api/sensor-count")
def api_sensor_count():
    sensors = monitor.get_available_sensors()
    return jsonify({"active_sensor_count": len(sensors), "sensor_list": sensors})


if __name__ == "__main__":
    print("Web dashboard starting...")
    if config.WEB_PORT != config.REQUESTED_WEB_PORT:
        print(
            f"Configured port {config.REQUESTED_WEB_PORT} is unavailable. "
            f"Using port {config.WEB_PORT}."
        )
    print(f"Dashboard URL: http://localhost:{config.WEB_PORT}")
    import logging

    log = logging.getLogger("werkzeug")
    log.setLevel(logging.ERROR)
    app.run(
        debug=False,
        host=config.WEB_HOST,
        port=config.WEB_PORT,
        use_reloader=False,
    )
