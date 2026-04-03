"""
Demo Data Generator — Synthetic sensor data source for testing without InfluxDB.
Generates realistic temperature readings with configurable anomaly injection.
"""
import random
import math
from datetime import datetime, timedelta, timezone
import config


class DemoDataGenerator:
    """
    Mimics the InfluxDBManager interface so that the main loop can
    seamlessly switch between real and demo data sources.
    """

    def __init__(self):
        self.running = True
        self.device_count = config.DEMO_DEVICE_COUNT
        self.sensor_count = config.DEMO_SENSOR_COUNT
        self.temp_min = config.DEMO_TEMP_MIN
        self.temp_max = config.DEMO_TEMP_MAX
        self.anomaly_prob = config.DEMO_ANOMALY_PROBABILITY

        # Build device / sensor topology
        self.devices = [f"device_{i+1:03d}" for i in range(self.device_count)]
        self.sensors = []
        sensor_id = 1
        for device in self.devices:
            sensors_per_device = max(1, self.sensor_count // self.device_count)
            for j in range(sensors_per_device):
                self.sensors.append((f"{device}_sensor_{sensor_id}", device))
                sensor_id += 1

        # Per-sensor state (for smooth random walk)
        self._last_temp = {}
        for sensor_name, _ in self.sensors:
            base = (self.temp_min + self.temp_max) / 2
            self._last_temp[sensor_name] = base + random.uniform(-2, 2)

    # ── Public interface (mirrors InfluxDBManager) ───────────

    def get_active_devices(self):
        """Return list of (sensor_name, device_name) tuples."""
        return list(self.sensors)

    def read(self, device_name, sensor_name, start_time, end_time):
        """
        Generate a single synthetic reading for the given sensor.
        Returns a list with one record (same format as InfluxDBManager.read).
        """
        now = datetime.now(timezone.utc)

        # Determine day / night for temperature profile
        local_hour = (now + timedelta(hours=config.UTC_OFFSET_HOURS)).hour
        is_day = config.DAY_START_HOUR <= local_hour < config.DAY_END_HOUR

        # Base temperature varies by time of day
        if is_day:
            base_center = (self.temp_min + self.temp_max) / 2 + 3
        else:
            base_center = (self.temp_min + self.temp_max) / 2 - 3

        # Sinusoidal daily variation
        hour_fraction = local_hour / 24.0
        daily_variation = 4 * math.sin(2 * math.pi * hour_fraction)

        # Random walk from last value
        prev = self._last_temp.get(sensor_name, base_center)
        step = random.gauss(0, 0.5)
        mean_revert = (base_center + daily_variation - prev) * 0.1
        temperature = prev + step + mean_revert

        # Anomaly injection
        if random.random() < self.anomaly_prob:
            anomaly_offset = random.choice([-1, 1]) * random.uniform(15, 30)
            temperature += anomaly_offset

        # Clamp to reasonable range
        temperature = round(max(-10, min(120, temperature)), 2)
        self._last_temp[sensor_name] = temperature

        record = {
            "timestamp": now.isoformat(),
            "device_name": device_name,
            "sensor_name": sensor_name,
            "temperature": temperature,
        }
        return [record]

    def stop(self):
        """Graceful shutdown (no-op for demo)."""
        self.running = False
