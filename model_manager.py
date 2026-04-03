"""
Model Manager — Trains, stores, and serves Isolation Forest models.
Supports per-sensor day/night models with periodic retraining.
"""
import os
import pandas as pd
import numpy as np
import pickle
from datetime import datetime, timedelta
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
import csv
import logging

import config


class ModelManager:
    def __init__(self, readings_per_poll=None):
        if readings_per_poll is None:
            readings_per_poll = config.READINGS_PER_POLL

        self.general_model = None
        self.sensor_models = {}  # Per-sensor models
        self.known_sensors = set()
        self.models_dir = config.MODELS_DIR
        self.current_phase = "WAITING_FOR_DATA"
        self.data_count = 0
        self.readings_per_poll = readings_per_poll
        self.required_data_count = self.readings_per_poll * config.MIN_DATA_FOR_TRAINING

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler("model_manager.log"),
                logging.StreamHandler(),
            ],
        )
        self.logger = logging.getLogger(__name__)

        if not os.path.exists(self.models_dir):
            os.makedirs(self.models_dir)

        self.load_general_model()

    # ── Dynamic Threshold ────────────────────────────────────

    def calculate_dynamic_threshold(self, model, training_data, contamination=None):
        """Compute a data-driven anomaly score threshold."""
        if contamination is None:
            contamination = config.CONTAMINATION
        try:
            scores = model.decision_function(training_data)
            threshold_percentile = contamination * 100
            dynamic_threshold = np.percentile(scores, threshold_percentile)
            self.logger.info(
                f"Dynamic threshold: {dynamic_threshold:.4f} "
                f"(contamination: {contamination})"
            )
            return dynamic_threshold
        except Exception as e:
            self.logger.error(f"Dynamic threshold error: {e}")
            return 0

    # ── Synthetic Data Filter ────────────────────────────────

    def filter_synthetic_data(self, df):
        """Remove likely synthetic rows (regular +3 steps)."""
        try:
            real_data = []
            for i, row in df.iterrows():
                is_synthetic = False
                if i > 0:
                    prev_temp = float(df.iloc[i - 1]["temperature"])
                    curr_temp = float(row["temperature"])
                    diff = curr_temp - prev_temp
                    if abs(diff) % 3 == 0 and diff > 0:
                        is_synthetic = True
                if not is_synthetic:
                    real_data.append(row)

            filtered = pd.DataFrame(real_data)
            removed = len(df) - len(filtered)
            if removed > 0:
                self.logger.info(
                    f"Synthetic filter: removed {removed}, kept {len(filtered)} real rows"
                )
            return filtered
        except Exception as e:
            self.logger.error(f"Synthetic filter error: {e}")
            return df

    # ── CSV Helpers ──────────────────────────────────────────

    def get_data_count(self, csv_file):
        """Return total row count in the CSV."""
        try:
            if not os.path.exists(csv_file):
                return 0
            with open(csv_file, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                next(reader, None)
                count = 0
                for row in reader:
                    if row and len(row) >= 4 and row[0].strip():
                        count += 1
                return count
        except Exception as e:
            print(f"CSV count error: {e}")
            return 0

    def get_current_phase(self, data_count):
        """Determine training phase based on collected data."""
        if data_count < self.required_data_count:
            return "WAITING_FOR_DATA"
        elif self.required_data_count <= data_count < self.required_data_count * 15:
            return "SENSOR_MODELS"
        else:
            return "COMPLETED"

    # ── Time-of-day ──────────────────────────────────────────

    def is_day_time(self, timestamp_str):
        """Check if a timestamp falls in daytime (local timezone)."""
        try:
            if "Z" in timestamp_str:
                dt = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
            else:
                dt = datetime.fromisoformat(timestamp_str)
            local_time = dt + timedelta(hours=config.UTC_OFFSET_HOURS)
            hour = local_time.hour
            return config.DAY_START_HOUR <= hour < config.DAY_END_HOUR
        except Exception as e:
            print(f"Time check error: {e}")
            return True

    # ── Data Loading ─────────────────────────────────────────

    def load_data_from_csv(self, csv_file, start_row=None, end_row=None, sensor_name=None):
        """Load data from CSV with optional row range and sensor filter."""
        try:
            if not os.path.exists(csv_file):
                return pd.DataFrame()
            df = pd.read_csv(csv_file, encoding="utf-8")

            if sensor_name:
                df = df[df["sensor_name"] == sensor_name]

            if start_row is not None and end_row is not None:
                df = df.iloc[start_row:end_row]
            elif start_row is not None:
                df = df.iloc[start_row:]
            elif end_row is not None:
                df = df.iloc[:end_row]
            return df
        except Exception as e:
            print(f"CSV load error: {e}")
            return pd.DataFrame()

    # ── Training ─────────────────────────────────────────────

    def _train_isolation_forest(self, data_array, label=""):
        """Train a single Isolation Forest model on 1-D temperature data."""
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(data_array)

        model = IsolationForest(
            contamination=config.CONTAMINATION,
            random_state=42,
            n_estimators=config.N_ESTIMATORS,
        )
        model.fit(scaled)
        threshold = self.calculate_dynamic_threshold(model, scaled)
        self.logger.info(
            f"✅ {label} model trained (threshold: {threshold:.4f})"
        )
        return model, scaler, threshold

    def train_general_model(self, csv_file):
        """Train a general model on the first batch of data."""
        try:
            self.logger.info(
                f"🤖 General model training starting... "
                f"(expected: {self.required_data_count})"
            )
            df = self.load_data_from_csv(csv_file, start_row=0, end_row=30)

            if len(df) < self.required_data_count:
                self.logger.error(
                    f"❌ Insufficient data: {len(df)}/{self.required_data_count}"
                )
                return None

            df = self.filter_synthetic_data(df)
            if len(df) < 15:
                self.logger.error(f"❌ Too few real rows after filter: {len(df)}")
                return None

            day_data, night_data = [], []
            for _, row in df.iterrows():
                temp = float(row["temperature"])
                if self.is_day_time(row["timestamp"]):
                    day_data.append(temp)
                else:
                    night_data.append(temp)

            self.logger.info(
                f"📊 Day data: {len(day_data)}, Night data: {len(night_data)}"
            )

            general_model = {}

            # Day model
            if len(day_data) >= 5:
                m, s, t = self._train_isolation_forest(
                    np.array(day_data).reshape(-1, 1), "Day"
                )
                general_model["day_model"] = m
                general_model["day_scaler"] = s
                general_model["day_threshold"] = t
            else:
                self.logger.warning("⚠️ Insufficient day data for model")
                general_model.update(day_model=None, day_scaler=None, day_threshold=None)

            # Night model
            if len(night_data) >= 5:
                m, s, t = self._train_isolation_forest(
                    np.array(night_data).reshape(-1, 1), "Night"
                )
                general_model["night_model"] = m
                general_model["night_scaler"] = s
                general_model["night_threshold"] = t
            else:
                self.logger.warning("⚠️ Insufficient night data for model")
                general_model.update(
                    night_model=None, night_scaler=None, night_threshold=None
                )

            if general_model.get("day_model") or general_model.get("night_model"):
                self.general_model = general_model
                self.save_general_model(general_model)
                self.logger.info("✅ General model trained and saved!")
                return general_model
            else:
                self.logger.error("❌ No model could be trained!")
                return None
        except Exception as e:
            self.logger.error(f"❌ General model training error: {e}")
            return None

    def train_sensor_models(self, csv_file, sensor_name, data_count):
        """Train sensor-specific day/night models."""
        try:
            self.logger.info(
                f"🤖 Training sensor model for {sensor_name}..."
            )
            df = self.load_data_from_csv(
                csv_file, start_row=0, end_row=self.required_data_count,
                sensor_name=sensor_name
            )

            if len(df) < 10:
                self.logger.error(f"❌ {sensor_name}: insufficient data ({len(df)})")
                return False

            df = self.filter_synthetic_data(df)
            if len(df) < 5:
                self.logger.error(f"❌ {sensor_name}: too few after filter ({len(df)})")
                return False

            day_data, night_data = [], []
            for _, row in df.iterrows():
                temp = float(row["temperature"])
                if self.is_day_time(row["timestamp"]):
                    day_data.append(temp)
                else:
                    night_data.append(temp)

            self.logger.info(
                f"📊 {sensor_name} — Day: {len(day_data)}, Night: {len(night_data)}"
            )

            if sensor_name not in self.sensor_models:
                self.sensor_models[sensor_name] = {
                    "day_model": None, "night_model": None,
                    "day_scaler": None, "night_scaler": None,
                    "day_threshold": None, "night_threshold": None,
                    "locked": False,
                }

            if len(day_data) >= 5:
                m, s, t = self._train_isolation_forest(
                    np.array(day_data).reshape(-1, 1), f"{sensor_name} Day"
                )
                self.sensor_models[sensor_name].update(
                    day_model=m, day_scaler=s, day_threshold=t
                )
            else:
                self.logger.warning(f"⚠️ {sensor_name}: insufficient day data")

            if len(night_data) >= 5:
                m, s, t = self._train_isolation_forest(
                    np.array(night_data).reshape(-1, 1), f"{sensor_name} Night"
                )
                self.sensor_models[sensor_name].update(
                    night_model=m, night_scaler=s, night_threshold=t
                )
            else:
                self.logger.warning(f"⚠️ {sensor_name}: insufficient night data")

            self.save_sensor_model(sensor_name)
            return True
        except Exception as e:
            self.logger.error(f"❌ {sensor_name} sensor model error: {e}")
            return False

    def update_sensor_models(self, csv_file, sensor_name, data_count):
        """Retrain sensor model on the latest sliding window of data."""
        try:
            self.logger.info(
                f"🔄 Updating {sensor_name} model (last {self.required_data_count} points)..."
            )
            start_row = max(0, data_count - self.required_data_count)
            df = self.load_data_from_csv(
                csv_file, start_row=start_row, end_row=data_count,
                sensor_name=sensor_name
            )

            self.logger.info(
                f"📊 {sensor_name} update: rows {start_row}-{data_count}, {len(df)} records"
            )

            if len(df) < 10:
                self.logger.error(f"❌ {sensor_name}: insufficient update data ({len(df)})")
                return False

            df = self.filter_synthetic_data(df)
            if len(df) < 5:
                self.logger.error(
                    f"❌ {sensor_name}: too few after filter ({len(df)})"
                )
                return False

            day_data, night_data = [], []
            for _, row in df.iterrows():
                temp = float(row["temperature"])
                if self.is_day_time(row["timestamp"]):
                    day_data.append(temp)
                else:
                    night_data.append(temp)

            self.logger.info(
                f"📊 {sensor_name} update — Day: {len(day_data)}, Night: {len(night_data)}"
            )

            if sensor_name not in self.sensor_models:
                self.sensor_models[sensor_name] = {
                    "day_model": None, "night_model": None,
                    "day_scaler": None, "night_scaler": None,
                    "day_threshold": None, "night_threshold": None,
                    "locked": False,
                }

            self.sensor_models[sensor_name]["locked"] = True

            if len(day_data) >= 5:
                m, s, t = self._train_isolation_forest(
                    np.array(day_data).reshape(-1, 1), f"{sensor_name} Day (update)"
                )
                self.sensor_models[sensor_name].update(
                    day_model=m, day_scaler=s, day_threshold=t
                )

            if len(night_data) >= 5:
                m, s, t = self._train_isolation_forest(
                    np.array(night_data).reshape(-1, 1), f"{sensor_name} Night (update)"
                )
                self.sensor_models[sensor_name].update(
                    night_model=m, night_scaler=s, night_threshold=t
                )

            self.sensor_models[sensor_name]["locked"] = False
            self.save_sensor_model(sensor_name)
            return True
        except Exception as e:
            self.logger.error(f"❌ {sensor_name} model update error: {e}")
            return False

    # ── Model Management ─────────────────────────────────────

    def check_and_manage_models(self, csv_file):
        """Periodic check: train or update models based on data count."""
        try:
            data_count = self.get_data_count(csv_file)
            current_phase = self.get_current_phase(data_count)
            self.logger.info(f"📊 Total data: {data_count}, Phase: {current_phase}")

            if current_phase == "WAITING_FOR_DATA":
                self.logger.info(
                    f"⏳ Waiting for data... "
                    f"({data_count}/{self.required_data_count})"
                )
                return

            elif current_phase == "SENSOR_MODELS":
                self.logger.info(
                    f"🎯 Sensor models phase "
                    f"({data_count}/{self.required_data_count * 15})"
                )
                for sensor_name in self.known_sensors:
                    if data_count == self.required_data_count:
                        self.logger.info(f"🤖 Initial training for {sensor_name}...")
                        self.train_sensor_models(csv_file, sensor_name, data_count)
                    elif (
                        data_count > self.required_data_count
                        and (data_count - self.required_data_count)
                        % (self.required_data_count // 2)
                        == 0
                    ):
                        self.logger.info(f"🔄 Updating model for {sensor_name}...")
                        self.update_sensor_models(csv_file, sensor_name, data_count)
                return

            elif current_phase == "COMPLETED":
                self.logger.info(
                    f"✅ {self.required_data_count * 15} data points reached. "
                    "System in stable mode."
                )
                return
        except Exception as e:
            self.logger.error(f"❌ Model management error: {e}")

    # ── Persistence ──────────────────────────────────────────

    def save_general_model(self, model):
        try:
            path = os.path.join(self.models_dir, "general_model.pkl")
            with open(path, "wb") as f:
                pickle.dump(model, f)
            self.logger.info(f"💾 General model saved: {path}")
        except Exception as e:
            self.logger.error(f"❌ General model save error: {e}")

    def load_general_model(self):
        try:
            path = os.path.join(self.models_dir, "general_model.pkl")
            if os.path.exists(path):
                with open(path, "rb") as f:
                    self.general_model = pickle.load(f)
                self.logger.info(f"📂 General model loaded: {path}")
                return True
            return False
        except Exception as e:
            self.logger.error(f"❌ General model load error: {e}")
            return False

    def save_sensor_model(self, sensor_name):
        try:
            path = os.path.join(self.models_dir, f"sensor_model_{sensor_name}.pkl")
            with open(path, "wb") as f:
                pickle.dump(self.sensor_models[sensor_name], f)
            self.logger.info(f"💾 Sensor model saved: {path}")
        except Exception as e:
            self.logger.error(f"❌ Sensor model save error: {e}")

    def load_sensor_model(self, sensor_name):
        try:
            path = os.path.join(self.models_dir, f"sensor_model_{sensor_name}.pkl")
            if os.path.exists(path):
                with open(path, "rb") as f:
                    self.sensor_models[sensor_name] = pickle.load(f)
                self.logger.info(f"📂 Sensor model loaded: {path}")
                return True
            return False
        except Exception as e:
            self.logger.error(f"❌ Sensor model load error: {e}")
            return False

    # ── Model Selection ──────────────────────────────────────

    def get_model_for_detection(self, sensor_name, timestamp_str, data_count):
        """Select the appropriate model for anomaly detection."""
        try:
            current_phase = self.get_current_phase(data_count)
            is_day = self.is_day_time(timestamp_str)
            model_key = "day_model" if is_day else "night_model"
            scaler_key = "day_scaler" if is_day else "night_scaler"
            threshold_key = "day_threshold" if is_day else "night_threshold"
            period_label = "DAY" if is_day else "NIGHT"

            if current_phase == "SENSOR_MODELS":
                if (
                    sensor_name in self.sensor_models
                    and model_key in self.sensor_models[sensor_name]
                    and self.sensor_models[sensor_name][model_key] is not None
                ):
                    locked = self.sensor_models[sensor_name].get("locked", False)
                    lock_icon = "🔒" if locked else ""
                    return {
                        "model": self.sensor_models[sensor_name][model_key],
                        "scaler": self.sensor_models[sensor_name][scaler_key],
                        "threshold": self.sensor_models[sensor_name][threshold_key],
                        "type": f"SENSOR-{period_label}{lock_icon}",
                    }
                else:
                    return {
                        "model": None,
                        "scaler": None,
                        "threshold": None,
                        "type": f"WAITING-{period_label}",
                    }

            return None
        except Exception as e:
            print(f"❌ Model selection error: {e}")
            return None

    def register_sensor(self, sensor_name):
        """Register a new sensor in the system."""
        if sensor_name not in self.known_sensors:
            self.known_sensors.add(sensor_name)
            print(f"📝 Sensor registered: {sensor_name}")
            self.load_sensor_model(sensor_name)
