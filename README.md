# 🔍 IoT Sensor Anomaly Detection System

A real-time anomaly detection system for IoT temperature sensors, powered by **Isolation Forest** and **Z-Score** hybrid machine learning algorithms. Features a modern web dashboard for live monitoring with automatic model retraining.

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-2.3-000?logo=flask)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-F7931E?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

- **Hybrid Anomaly Detection** — Combines Isolation Forest (unsupervised ML) with Z-Score (statistical) for high-confidence anomaly flagging
- **Day/Night Aware Models** — Trains separate models for daytime and nighttime temperature profiles
- **Auto-Retraining** — Models are periodically retrained on a sliding window of recent data
- **Modern Web Dashboard** — Real-time Chart.js visualizations with dark/light theme toggle
- **Demo Mode** — Run the entire system without any database with synthetic data generation
- **Configurable** — All parameters controlled via `.env` environment file

## 🏗️ Architecture

```mermaid
graph TD
    subgraph "Data Sources"
        A[InfluxDB - Live Mode]
        B[DemoDataGenerator - Demo Mode]
    end

    subgraph "Core System (Python)"
        C[main.py - Orchestrator]
        D[ModelManager - ML Training]
        E[AnomalyDetector - Hybrid Logic]
        F[(CSV Storage - sensor_data.csv)]
    end

    subgraph "Presentation Layer"
        G[Flask Web Server]
        H[Chart.js Dashboard]
    end

    A --> C
    B --> C
    C --> D
    C --> E
    D --> C
    E --> C
    C --> F
    F --> G
    G --> H
```

## 📁 Project Structure

```
├── main.py                  # Entry point — orchestrates the pipeline
├── config.py                # Configuration from .env
├── model_manager.py         # ML model training, storage, selection
├── anomaly_detector.py      # Hybrid anomaly detection (IsoForest + Z-Score)
├── influxdb_manager.py      # InfluxDB data source (live mode)
├── demo_data_generator.py   # Synthetic data source (demo mode)
├── web_server.py            # Flask web server + REST API
├── web_demo.py              # Quick dashboard demo script
├── templates/
│   └── dashboard.html       # Modern responsive dashboard UI
├── models/                  # Trained model files (.pkl)
├── requirements.txt         # Python dependencies
├── .env.example             # Example configuration
└── .gitignore
```

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/iot-anomaly-detection.git
cd iot-anomaly-detection
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env if needed (defaults work for demo mode)
```

### 3. Run (Demo Mode)

```bash
python main.py
```

The system will:
- Generate synthetic sensor data
- Start training models after 1440 data points
- Open the web dashboard at `http://localhost:5050`
- Detect anomalies in real-time

### 4. Run (Live Mode — with InfluxDB)

```bash
# In .env, set:
# RUN_MODE=live
# INFLUXDB_URL=http://your-influxdb:8086
# INFLUXDB_TOKEN=your_token
# INFLUXDB_ORG=your_org
# INFLUXDB_BUCKET=your_bucket

pip install influxdb-client
python main.py
```

## 📊 Web Dashboard

The dashboard provides three main visualizations:

| Chart | Description |
|-------|-------------|
| **Sensor Averages** | Bar chart showing running average temperature per sensor |
| **Sensor Detail** | Line chart with last 6 readings for a selected sensor |
| **Anomaly Overview** | Grouped bar chart — normal values in color, anomalies in red |

**Additional features:**
- 🌙/☀️ Dark / Light theme toggle
- 📈 Real-time stat cards (active sensors, average temp, data points, anomaly count)
- 🔄 Auto-refresh every 5 seconds
- 📱 Fully responsive design

## 🧠 How It Works

### Anomaly Detection Pipeline

1. **Data Collection** — Temperature readings are collected every 60 seconds
2. **Phase 1 (0 → 1440 pts)** — Data accumulation, no detection
3. **Phase 2 (1440+ pts)** — Per-sensor day/night Isolation Forest models are trained
4. **Detection** — Each new reading is scored by both:
   - **Isolation Forest** → anomaly score vs. dynamic threshold
   - **Z-Score** → statistical deviation (3σ rule)
5. **Hybrid Decision**:
   - Both agree → **HIGH confidence** anomaly
   - One flags → **MEDIUM confidence** anomaly
   - Neither → Normal
6. **Periodic Retraining** — Models update every ~720 new data points

### Model Details

| Parameter | Value | Description |
|-----------|-------|-------------|
| `contamination` | 0.05 | Expected anomaly ratio (5%) |
| `n_estimators` | 100 | Number of isolation trees |
| `z_threshold` | 3.0 | Standard deviations for Z-Score |
| `random_state` | 42 | Reproducible results |

## 🔌 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Dashboard UI |
| `/api/sensors` | GET | List of active sensors |
| `/api/averages` | GET | Average temperatures per sensor |
| `/api/general-average` | GET | Overall average temperature |
| `/api/last6/<sensor>` | GET | Last 6 readings for a sensor |
| `/api/last3` | GET | Last 3 readings for all sensors |
| `/api/devices` | GET | List of devices |
| `/api/device-average/<device>` | GET | Average for a specific device |
| `/api/sensor-count` | GET | Number of active sensors |
| `/api/time-range-average?start=...&end=...` | GET | Average in a time range |

## ⚙️ Configuration

All settings are configurable via `.env` file. See [.env.example](.env.example) for the full list.

Key settings:

```env
RUN_MODE=demo              # "demo" or "live"
MIN_DATA_FOR_TRAINING=1440 # Data points before training starts
POLL_INTERVAL_SECONDS=60   # Data collection interval
WEB_PORT=5050              # Dashboard port (auto-falls back if occupied)
CONTAMINATION=0.05         # Isolation Forest sensitivity
Z_SCORE_THRESHOLD=3.0      # Z-Score sensitivity
```

## 🛠️ Tech Stack

- **Python 3.8+** — Core language
- **scikit-learn** — Isolation Forest algorithm
- **NumPy / Pandas** — Data processing
- **SciPy** — Statistical computations
- **Flask** — Web server and REST API
- **Chart.js** — Frontend charting
- **InfluxDB** (optional) — Time-series database

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

<p align="center">
  Built with ❤️ for IoT monitoring
</p>
