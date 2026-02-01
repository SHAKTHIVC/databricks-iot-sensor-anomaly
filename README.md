# 🚀 IoT Sensor Anomaly Detection System (Databricks + Streamlit)

An end-to-end **cloud-powered IoT anomaly detection system** that combines **multiple statistical and ML-based models in Databricks** with an **interactive Streamlit dashboard** for real-time visualization, severity analysis, and root cause insights.

---

## 📌 Overview

This project implements a **hybrid anomaly detection pipeline** for IoT sensor data using Databricks.  
Detected anomalies, severity levels, and root cause classifications are stored in a Databricks SQL table and consumed by a **decoupled Streamlit dashboard** for monitoring and analysis.

The system is designed with **scalability, modularity, and production-style separation of concerns** in mind.

---

## 🧠 Anomaly Detection Approach (Databricks)

The anomaly detection logic is executed entirely in **Databricks**, leveraging multiple complementary techniques:

- **Z-Score Detection** – Statistical deviation-based anomalies  
- **IQR (Interquartile Range)** – Robust outlier detection  
- **Rolling Statistics** – Short-term drift and spike detection  
- **Isolation Forest** – ML-based pattern anomaly detection  
- **Hybrid Scoring Engine** – Combines multiple signals into a unified anomaly decision  
- **RCA Rules Engine** – Classifies anomalies into interpretable root causes  

Final outputs include:
- `final_anomaly` (boolean)
- `hybrid_score`
- `severity` (low / medium / high)
- `rca` (root cause label)

These results are written to a **Databricks SQL table**.

---

## 📊 Streamlit Dashboard Features

The Streamlit app acts purely as a **visualization and analytics layer**:

- 📈 Interactive time-series sensor plots  
- 🚨 Highlighted anomaly points  
- 🎛 Severity-based filtering  
- 🧠 Root Cause Analysis (RCA) table  
- 📊 Summary metrics (total anomalies, high severity count, dominant RCA)  

> ⚠️ The dashboard **does not run ML models** — it only consumes processed results from Databricks SQL.

---

## 🗂 Project Structure

iot-sensor-anomaly-databricks/
├── app.py # Streamlit dashboard
├── requirements.txt
├── README.md
├── .gitignore
│
├── databricks_analyzer/ # Hybrid & RCA logic (Databricks-side)
│ ├── hybrid_engine.py
│ └── rca_rules.py
│
├── databricks_models/ # Anomaly detection models (Databricks-side)
│ ├── zscore.py
│ ├── iqr.py
│ ├── rolling_stats.py
│ └── isolation_forest.py
│
├── ServerHostName.txt # (ignored) Databricks host
├── HTTPPath.txt # (ignored) SQL warehouse path
├── Token.txt # (ignored) Access token
└── venv/

🏗 System Architecture
IoT Sensor Data
      ↓
Databricks ML Models
(Z-score, IQR, Rolling, Isolation Forest)
      ↓
Hybrid Anomaly Engine + RCA Rules
      ↓
Databricks SQL Table (sensor_anomalies)
      ↓
Streamlit Dashboard (Visualization Only)
