"""
InfluxDB Manager — Reads time-series sensor data from InfluxDB.
Only used when RUN_MODE is set to "live" in config.
"""
import json
import re
from datetime import datetime, timezone
from influxdb_client import InfluxDBClient

import config


class InfluxDBManager:
    def __init__(self):
        self.url = config.INFLUXDB_URL
        self.token = config.INFLUXDB_TOKEN
        self.org = config.INFLUXDB_ORG
        self.bucket = config.INFLUXDB_BUCKET
        self.measurement = config.INFLUXDB_MEASUREMENT
        try:
            self.client = InfluxDBClient(url=self.url, token=self.token, org=self.org)
            self.query_api = self.client.query_api()
        except Exception as e:
            print(f"InfluxDB connection error: {e}")
            raise
        self.running = True

    def get_active_devices(self):
        """
        Discover all sensor/device pairs from InfluxDB tag values.
        Returns list of (sensor_name, device_name) tuples.
        """
        sensor_query = f'''
        import "influxdata/influxdb/schema"
        schema.tagValues(bucket: "{self.bucket}", tag: "sensor_name")
        '''

        device_query = f'''
        import "influxdata/influxdb/schema"
        schema.tagValues(bucket: "{self.bucket}", tag: "device_name")
        '''

        try:
            # Fetch sensor names
            sensor_result = self.query_api.query(sensor_query, org=self.org)
            all_sensors = [
                record.get_value()
                for table in sensor_result
                for record in table.records
                if record.get_value()
            ]

            # Fetch device names
            device_result = self.query_api.query(device_query, org=self.org)
            all_devices = [
                record.get_value()
                for table in device_result
                for record in table.records
                if record.get_value()
            ]

            print(f"Sensors found in InfluxDB ({len(all_sensors)}):")
            for s in sorted(all_sensors):
                print(f"  - {s}")

            print(f"\nDevices found in InfluxDB ({len(all_devices)}):")
            for d in sorted(all_devices):
                print(f"  - {d}")

            sensor_pairs = []

            for sensor_name in all_sensors:
                if not sensor_name or not sensor_name.strip():
                    continue

                extracted_device = self._extract_device_from_sensor(sensor_name)

                if extracted_device in all_devices:
                    sensor_pairs.append((sensor_name, extracted_device))
                    print(f"✅ {sensor_name} -> Device: {extracted_device} (matched)")
                else:
                    best_match = self._find_best_device_match(
                        extracted_device, all_devices
                    )
                    if best_match:
                        sensor_pairs.append((sensor_name, best_match))
                        print(
                            f"🔄 {sensor_name} -> Device: {best_match} (closest match)"
                        )
                    else:
                        sensor_pairs.append((sensor_name, extracted_device))
                        print(
                            f"⚠️ {sensor_name} -> Device: {extracted_device} (no match)"
                        )

            print(f"\n📊 Total {len(sensor_pairs)} sensor/device pairs found")
            return sensor_pairs

        except Exception as e:
            print(f"❌ Failed to fetch sensor/device list: {e}")
            return []

    def _find_best_device_match(self, extracted_device, all_devices):
        """Find the closest matching device name."""
        if not extracted_device or not all_devices:
            return None

        if extracted_device in all_devices:
            return extracted_device

        # Partial match
        for device in all_devices:
            if (
                extracted_device.lower() in device.lower()
                or device.lower() in extracted_device.lower()
            ):
                return device

        # Prefix match
        for device in all_devices:
            if device.lower().startswith(
                extracted_device.lower()
            ) or extracted_device.lower().startswith(device.lower()):
                return device

        # Numeric match
        if extracted_device.isdigit():
            for device in all_devices:
                if extracted_device in device:
                    return device

        return None

    def _extract_device_from_sensor(self, sensor_name):
        """
        Extract device name from sensor name.
        Supported formats:
        - device_001_sensor_1  -> device_001
        - 0775_sensor_3       -> 0775
        """
        try:
            sensor_name = sensor_name.strip()

            # Pattern 1: _sensor with optional number suffix
            if "_sensor" in sensor_name.lower():
                pattern = r"_sensor\d*$"
                device_name = re.sub(pattern, "", sensor_name, flags=re.IGNORECASE)
                if device_name and device_name != sensor_name:
                    return device_name

            # Pattern 2: split by 'sensor' keyword
            if "sensor" in sensor_name.lower():
                parts = sensor_name.split("_")
                device_parts = []
                for part in parts:
                    if "sensor" in part.lower():
                        break
                    device_parts.append(part)
                if device_parts:
                    return "_".join(device_parts)

            # Pattern 3: trailing number
            number_pattern = r"\d+$"
            if re.search(number_pattern, sensor_name):
                device_name = re.sub(number_pattern, "", sensor_name).rstrip("_")
                if device_name:
                    return device_name

            return sensor_name

        except Exception as e:
            print(f"❌ Device extraction error ({sensor_name}): {e}")
            return sensor_name

    def read(self, device_name, sensor_name, start_time, end_time):
        """Read temperature records for a specific sensor in a time range."""
        print(f"📡 Querying {sensor_name} (Device: {device_name})...")

        try:
            start_dt = datetime.fromisoformat(
                start_time.replace("Z", "+00:00") if "Z" in start_time else start_time
            )
            end_dt = datetime.fromisoformat(
                end_time.replace("Z", "+00:00") if "Z" in end_time else end_time
            )
            start_dt = start_dt.astimezone(timezone.utc)
            end_dt = end_dt.astimezone(timezone.utc)
            start_str = start_dt.isoformat(timespec="seconds")
            end_str = end_dt.isoformat(timespec="seconds")
        except ValueError as e:
            print(f"❌ Timestamp format error: {e}")
            return []

        query = f'''
        from(bucket: "{self.bucket}")
          |> range(start: time(v: "{start_str}"), stop: time(v: "{end_str}"))
          |> filter(fn: (r) => r._measurement == "{self.measurement}")
          |> filter(fn: (r) => r.device_name == "{device_name}")
          |> filter(fn: (r) => r.sensor_name == "{sensor_name}")
          '''

        try:
            result = self.query_api.query(query, org=self.org)
            records = []
            raw_count = 0

            for table in result:
                for record in table.records:
                    raw_count += 1
                    try:
                        full_data = (
                            json.loads(record.get_value())
                            if record.get_value()
                            else {}
                        )

                        if full_data.get("temperature") is None:
                            continue

                        records.append(
                            {
                                "timestamp": record.get_time().isoformat(),
                                "device_name": record.values.get("device_name"),
                                "sensor_name": record.values.get("sensor_name"),
                                "temperature": float(full_data.get("temperature")),
                            }
                        )
                    except (json.JSONDecodeError, ValueError, TypeError):
                        continue

            if records:
                latest_temp = records[-1]["temperature"]
                print(
                    f"✅ {sensor_name}: {len(records)} records (Last: {latest_temp}°C)"
                )
                return records
            elif raw_count > 0:
                print(
                    f"⚠️ {sensor_name}: {raw_count} raw records but no temperature data"
                )
                return []
            else:
                print(f"❌ {sensor_name}: No data (last 2 minutes)")
                return []

        except Exception as e:
            print(f"❌ {sensor_name}: Query error — {e}")
            return []

    def stop(self):
        self.running = False
        try:
            self.client.close()
        except Exception as e:
            print(f"Connection close error: {e}")