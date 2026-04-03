"""
Anomaly Detector — Hybrid anomaly detection using Isolation Forest + Z-Score.
"""
import numpy as np
import json
import os
import logging
from datetime import datetime, timedelta

import config


class AnomalyDetector:
    def __init__(self):
        self.anomaly_results_file = config.ANOMALY_RESULTS_FILE

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler("anomaly_detector.log"),
                logging.StreamHandler(),
            ],
        )
        self.logger = logging.getLogger(__name__)

    # ── Z-Score Detection ────────────────────────────────────

    def calculate_z_score_anomaly(self, temperature, mean_temp, std_temp, threshold=None):
        """Detect anomaly using Z-Score (3-sigma rule)."""
        if threshold is None:
            threshold = config.Z_SCORE_THRESHOLD
        if std_temp == 0:
            return False, 0
        z_score = abs((temperature - mean_temp) / std_temp)
        is_anomaly = z_score > threshold
        return is_anomaly, z_score

    # ── Hybrid Detection ─────────────────────────────────────

    def hybrid_anomaly_detection(
        self, isolation_score, dynamic_threshold, z_score, z_threshold=None
    ):
        """
        Hybrid anomaly detection combining Isolation Forest and Z-Score.
        Returns (is_anomaly: bool, confidence: str).
        """
        if z_threshold is None:
            z_threshold = config.Z_SCORE_THRESHOLD

        isolation_anomaly = isolation_score < dynamic_threshold
        z_anomaly = z_score > z_threshold

        if isolation_anomaly and z_anomaly:
            confidence = "HIGH"
            final_decision = True
        elif isolation_anomaly or z_anomaly:
            confidence = "MEDIUM"
            final_decision = True
        else:
            confidence = "LOW"
            final_decision = False

        return final_decision, confidence

    # ── Training Statistics ──────────────────────────────────

    def get_training_statistics(self, csv_file=None):
        """Compute mean and std from the first 30 rows of the CSV."""
        if csv_file is None:
            csv_file = config.CSV_FILE
        try:
            if not os.path.exists(csv_file):
                return None, None

            temperatures = []
            with open(csv_file, "r", encoding="utf-8") as f:
                lines = f.readlines()

            for line in lines[1:31]:  # first 30 data rows
                if line.strip():
                    parts = line.strip().split(",")
                    if len(parts) >= 4:
                        temperatures.append(float(parts[3]))

            if temperatures:
                return np.mean(temperatures), np.std(temperatures, ddof=1)
            return None, None
        except Exception as e:
            print(f"Training statistics error: {e}")
            return None, None

    def get_sensor_training_statistics(self, sensor_name, csv_file=None):
        """Compute mean and std for a specific sensor from its CSV data."""
        if csv_file is None:
            csv_file = config.CSV_FILE
        try:
            if not os.path.exists(csv_file):
                return None, None

            temperatures = []
            with open(csv_file, "r", encoding="utf-8") as f:
                lines = f.readlines()

            for line in lines[1:]:
                if line.strip():
                    parts = line.strip().split(",")
                    if len(parts) >= 4 and parts[2] == sensor_name:
                        temperatures.append(float(parts[3]))

            if len(temperatures) >= 10:
                return np.mean(temperatures), np.std(temperatures, ddof=1)
            return None, None
        except Exception as e:
            print(f"Sensor training statistics error: {e}")
            return None, None

    # ── Result Persistence ───────────────────────────────────

    def save_anomaly_result(
        self, sensor_name, temperature, timestamp_str, is_anomaly, detection_type="GENERAL"
    ):
        """Save anomaly result to JSON file."""
        try:
            is_anomaly = bool(is_anomaly)

            if os.path.exists(self.anomaly_results_file):
                try:
                    with open(self.anomaly_results_file, "r", encoding="utf-8") as f:
                        results = json.load(f)
                except (json.JSONDecodeError, FileNotFoundError):
                    print("⚠️ Corrupted JSON, recreating...")
                    results = {}
            else:
                results = {}

            if sensor_name not in results:
                results[sensor_name] = []

            result = {
                "timestamp": str(timestamp_str),
                "temperature": float(temperature),
                "is_anomaly": is_anomaly,
                "detection_type": str(detection_type),
            }
            results[sensor_name].append(result)

            # Keep last 100 results per sensor
            if len(results[sensor_name]) > 100:
                results[sensor_name] = results[sensor_name][-100:]

            # Atomic write via temp file
            temp_file = self.anomaly_results_file + ".tmp"
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

            import shutil
            shutil.move(temp_file, self.anomaly_results_file)

        except Exception as e:
            print(f"Anomaly result save error: {e}")
            try:
                simple = {
                    sensor_name: [
                        {
                            "timestamp": str(timestamp_str),
                            "temperature": float(temperature),
                            "is_anomaly": bool(is_anomaly),
                            "detection_type": str(detection_type),
                        }
                    ]
                }
                with open(self.anomaly_results_file, "w", encoding="utf-8") as f:
                    json.dump(simple, f, ensure_ascii=False, indent=2)
            except:
                pass

    # ── Time-of-day helper ───────────────────────────────────

    def is_day_time(self, timestamp):
        try:
            dt = datetime.fromisoformat(
                timestamp.replace("Z", "+00:00") if "Z" in timestamp else timestamp
            )
            local_time = dt + timedelta(hours=config.UTC_OFFSET_HOURS)
            hour = local_time.hour
            return config.DAY_START_HOUR <= hour < config.DAY_END_HOUR
        except:
            return True

    # ── Main Detection Pipeline ──────────────────────────────

    def detect_anomaly(
        self,
        sensor_name,
        temperature,
        timestamp_str,
        model_manager,
        total_data_count,
        is_synthetic=False,
    ):
        try:
            synthetic_tag = "[SYNTHETIC] " if is_synthetic else ""

            if total_data_count < config.MIN_DATA_FOR_TRAINING:
                self.logger.info(
                    f"[TRAINING] {synthetic_tag}{sensor_name}: {temperature}°C "
                    f"(Model training {total_data_count}/{config.MIN_DATA_FOR_TRAINING})"
                )
                self.save_anomaly_result(
                    sensor_name, temperature, timestamp_str, False, "TRAINING"
                )
                return

            model_info = model_manager.get_model_for_detection(
                sensor_name, timestamp_str, total_data_count
            )

            if model_info is None:
                self.logger.warning(
                    f"[NO_MODEL] {synthetic_tag}{sensor_name}: {temperature}°C "
                    f"— Model not ready"
                )
                self.save_anomaly_result(
                    sensor_name, temperature, timestamp_str, False, "NO_MODEL"
                )
                return

            # Scale the input
            temp_array = np.array([[temperature]])
            if model_info["scaler"] is not None:
                temp_scaled = model_info["scaler"].transform(temp_array)
            else:
                temp_scaled = temp_array

            # Isolation Forest scoring
            model = model_info["model"]
            anomaly_score = model.decision_function(temp_scaled)[0]
            dynamic_threshold = model_info["threshold"]
            model_type = model_info["type"]

            # Z-Score calculation
            if "sensor-" in model_type.lower():
                mean_temp, std_temp = self.get_sensor_training_statistics(sensor_name)
                if mean_temp is None:
                    mean_temp, std_temp = self.get_training_statistics()
            else:
                mean_temp, std_temp = self.get_training_statistics()

            z_anomaly = False
            z_score = 0
            if mean_temp is not None and std_temp is not None:
                z_anomaly, z_score = self.calculate_z_score_anomaly(
                    temperature, mean_temp, std_temp
                )

            # Hybrid decision
            final_anomaly, confidence = self.hybrid_anomaly_detection(
                anomaly_score, dynamic_threshold, z_score
            )

            if final_anomaly:
                self.logger.warning(
                    f"🚨 {synthetic_tag}{sensor_name} ANOMALY DETECTED!"
                )
                self.logger.warning(f"    ├─ Temperature: {temperature}°C")
                self.logger.warning(
                    f"    ├─ Z-Score: {z_score:.3f} "
                    f"(3σ rule: {'ANOMALY' if z_anomaly else 'NORMAL'})"
                )
                self.logger.warning(
                    f"    ├─ Isolation Score: {anomaly_score:.3f} "
                    f"(Threshold: {dynamic_threshold:.3f})"
                )
                self.logger.warning(f"    ├─ Confidence: {confidence}")
                self.logger.warning(f"    ├─ Model: {model_type}")
                if mean_temp is not None and std_temp is not None:
                    self.logger.warning(
                        f"    └─ Mean: {mean_temp:.1f}°C ± {std_temp:.2f}°C"
                    )
            else:
                self.logger.info(
                    f"[{model_type}] {synthetic_tag}{sensor_name}: {temperature}°C "
                    f"— Normal (IsoScore: {anomaly_score:.3f}, Z: {z_score:.3f})"
                )

            self.save_anomaly_result(
                sensor_name,
                temperature,
                timestamp_str,
                final_anomaly,
                f"{model_type}-HYBRID",
            )

        except Exception as e:
            self.logger.error(f"❌ Anomaly detection error ({sensor_name}): {e}")