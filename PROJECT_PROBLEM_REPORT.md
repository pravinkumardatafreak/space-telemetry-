# GUVI | HCL Capstone Project Specification

---

## 🛰️ Project Title: Space Telemetry Anomaly & Satellite Failure Predictor (STAFP)
*Predictive Failure Modeling, Signal Degradation Analytics & Financial Risk Avoidance for Satellite Constellations*

---

### Project Overview Matrix

| Attribute | Details |
| :--- | :--- |
| **Project Title** | **Space Telemetry Anomaly & Satellite Failure Predictor (STAFP)**<br>*Predictive Failure Modeling, Signal Degradation Analytics & Financial Risk Avoidance for Satellite Constellations* |
| **Skills Takeaway From This Project** | • Multi-sensor time-series telemetry ingestion & windowing<br>• Deep Learning sequence modeling (PyTorch LSTM)<br>• Advanced SQL Windowing (`LAG`, moving averages, partitioned CTEs)<br>• Cost-sensitive classification & Confusion Matrix Economics (Recall-focused thresholding)<br>• Business ROI & Financial Risk Avoidance modeling<br>• Streamlit & Plotly executive decision support dashboard<br>• Modular Python architecture (PEP-8 compliance) |
| **Domain** | **Aerospace / Space Telemetry & Predictive Maintenance Analytics** |
| **Primary Dataset Source** | Kaggle: [`orvile/satellite-telemetry-data-anomaly-prediction`](https://www.kaggle.com/datasets/orvile/satellite-telemetry-data-anomaly-prediction) *(Downloaded to `data/` directory)* |

---

## 1. Problem Statement

Satellite constellations operating in Low Earth Orbit (LEO) and Geostationary Earth Orbit (GEO) are exposed to extreme environmental stresses, including solar radiation, thermal cycling, and orbital decay. Components such as gyroscopes, solar array deployers, reaction wheels, and communication transponders experience gradual degradation that eventually leads to critical subsystem failure.

Traditional satellite monitoring relies heavily on static, rule-based threshold alerts (e.g., triggering an alert only when temperature exceeds 85°C). However, static thresholds have major limitations:
1. **Late Warnings:** They trigger only *after* damage has occurred or failure is imminent.
2. **False Positives & Alarm Fatigue:** Transient solar flares or atmospheric noise trigger false alarms, prompting unnecessary ground station intervention.
3. **High SLA Penalty Costs:** Ground station operators and satellite service providers face severe financial penalties (often exceeding **$12,000/hour**) when communication link degradation breaches Service Level Agreements (SLAs).

### The Asymmetric Error Cost Challenge
In satellite operations, classification errors carry vastly asymmetric costs:
* **False Negative (Missed Failure):** The model predicts normal operation, but the satellite fails $\rightarrow$ **Massive SLA Penalty ($12,000/hr)**.
* **False Positive (False Alarm):** The model flags an anomaly, but the satellite is healthy $\rightarrow$ **Minor Ground Station Rerouting Cost ($850)**.

### Project Objective
Build an end-to-end, AI-powered predictive telemetry intelligence platform that:
1. Processes rolling multi-sensor telemetry streams (voltage, temperature, signal strength, atmospheric noise).
2. Uses a **PyTorch LSTM Neural Network** to capture subtle temporal degradation patterns hours before failure occurs.
3. Quantifies financial risk avoidance using a **Streamlit Executive Intelligence Hub**.

---

## 2. Business Use Cases

### Use Case 1: Real-Time Telemetry Anomaly Detection
* Continuously ingest multi-sensor telemetry streams and detect subtle non-linear anomalies before critical system shutdowns occur.

### Use Case 2: Signal Degradation & Volatility Trend Analyzer
* Utilize SQL window functions (`LAG`, moving averages) to compute instant signal drop rates ($\Delta S_t = S_t - S_{t-1}$) and smooth high-frequency atmospheric noise.

### Use Case 3: Predictive Maintenance & Ground Station Rerouting
* Provide ground operators with early lead times (6–24 hours) to re-route bandwidth to backup satellites before an SLA breach occurs.

### Use Case 4: Executive Financial ROI & Cost Avoidance Dashboard
* Translate machine learning metrics (Precision, Recall, PR-AUC) into direct business financial figures ($ Net Retained Capital).

---

## 3. Technical Approach & Workflow

```mermaid
graph TD
    A["Raw Telemetry Stream (Kaggle Dataset)"] --> B["SQL Windowing CTE (LAG & Moving Average)"]
    B --> C["Rolling Sequence Generator (N, Seq_Len, Features)"]
    C --> D["PyTorch LSTM Model (SatelliteFailurePredictor)"]
    D --> E["Logit Output & BCEWithLogitsLoss Training"]
    E --> F["Cost-Sensitive PR-AUC Threshold Tuning"]
    F --> G["Streamlit Executive Intelligence Dashboard"]
```

### 1. Dataset Preparation
* **Dataset:** Kaggle [`orvile/satellite-telemetry-data-anomaly-prediction`](https://www.kaggle.com/datasets/orvile/satellite-telemetry-data-anomaly-prediction)
* **Files Ingested:** `data/dataset.csv` and `data/segments.csv`
* **Primary Sensors:** Signal Strength (dB), Atmospheric Noise Index, Power Bus Voltage, Transponder Core Temperature, Orbital Velocity.

### 2. Time-Series Feature Engineering (SQL & Pandas)
* **First-Order Differencing:** $\Delta S_t = S_t - S_{t-1}$ to transform non-stationary telemetry into stationary signals.
* **Rolling Low-Pass Filtering:** 7-sample moving average (`AVG(...) OVER (ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)`) to eliminate noise spikes without introducing data leakage.

### 3. Deep Learning Sequence Modeling (PyTorch)
* **Architecture:** `SatelliteFailurePredictor` (LSTM + Fully Connected Linear layer).
* **Input Shape:** `(Batch_Size, Sequence_Length=10, Num_Features=4)`
* **Loss Function:** `nn.BCEWithLogitsLoss()` for numerical stability via the log-sum-exp trick.

### 4. Financial ROI & Cost Avoidance Model
* Compute Net Monthly Savings:
  $$\text{Net Savings} = (\text{Failures Prevented} \times \text{SLA Penalty/hr}) - (\text{Failures Prevented} \times \text{Rerouting Cost})$$

### 5. Deployment
* **Framework:** Streamlit + Plotly Express.
* **Optimization:** Streamlit caching (`@st.cache_resource` for PyTorch model weights, `@st.cache_data` for data loading).

---

## 4. Expected Results & Impact

1. **Early Failure Detection:** Predict satellite anomalies 6–12 hours prior to subsystem shutdown with **>92% Recall**.
2. **Financial Cost Avoidance:** Prevent an estimated **$80,000+ monthly** in ground station SLA breach penalties.
3. **Operational Reliability:** Reduce unneeded manual interventions by filtering out transient noise spikes.

---

## 5. Project Evaluation Metrics

| Metric Category | Target Metric | Target Threshold | Rationale |
| :--- | :--- | :--- | :--- |
| **Model Classification** | **Recall** | **> 90%** | Minimizes False Negatives (high-cost SLA breaches) |
| **Model Precision** | **PR-AUC** | **> 0.88** | Evaluates performance under extreme class imbalance |
| **Business Impact** | **Net Cost Avoidance ($)** | **Maximized** | Translates model predictions into ROI |
| **Code Quality** | **PEP-8 & Modular Design** | **100% Pass** | Clean functions, type hints, docstrings |

---

## 6. Technical Tags
`PyTorch` `LSTM` `Time-Series Analytics` `SQL CTEs` `Window Functions` `Streamlit` `Plotly` `Cost-Sensitive Learning` `Predictive Maintenance` `Kaggle Telemetry Data` `PEP-8`

---

## 7. Deliverables & Project Guidelines

1. **Python Codebase (GitHub):**
   * `src/models/lstm_predictor.py` — PyTorch neural network module.
   * `src/data_pipeline.py` — Sequence window generator.
   * `sql/feature_engineering.sql` — SQL CTE window query.
   * `app.py` — Streamlit interactive hub.
2. **Dataset:** Ingested in `data/` directory.
3. **Documentation:** `README.md` and `PROJECT_PROBLEM_REPORT.md`.
