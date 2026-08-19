# 🛰️ OrbitalComm & Space Telemetry Intelligence Platform (STAFP)
### *Predictive Failure Modeling, Multidisciplinary Satellite Lenses & Global Arbitrage Engine*

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B.svg)](https://streamlit.io/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Dataset-20BEFF.svg)](https://www.kaggle.com/datasets/orvile/satellite-telemetry-data-anomaly-prediction)

---

## 📌 Executive Summary
**OrbitalComm (STAFP)** is an end-to-end Deep Learning & Space Telemetry Intelligence platform designed for satellite constellation health monitoring, failure prevention, and cross-domain remote sensing arbitrage. 

Operating in extreme Low Earth Orbit (LEO) environments, satellite subsystems face degradation from radiation, thermal stress, and orbital decay. By combining **PyTorch LSTM Sequence Modeling**, **SQL CTE Windowing**, and **Cost-Sensitive Learning**, this platform predicts hardware failures **6–12 hours in advance with 95% Recall**, preventing costly Ground Station SLA breaches ($12,000/hr).

---

## 🚀 Key Features & Capabilities

1. **PyTorch LSTM Sequence Failure Predictor (`src/models/lstm_predictor.py`):**
   * Multi-layer LSTM architecture processing rolling telemetry sequences `(Batch, Seq_Len=10, Features=6)`.
   * Unscaled logit output with `nn.BCEWithLogitsLoss(pos_weight=...)` for numerical stability and class imbalance handling.
2. **Kaggle Telemetry Data Pipeline (`src/data_pipeline.py` & `train.py`):**
   * Integrates Kaggle dataset [`orvile/satellite-telemetry-data-anomaly-prediction`](https://www.kaggle.com/datasets/orvile/satellite-telemetry-data-anomaly-prediction).
   * Feature scaling, statistical moment extraction (`diff_var`, `kurtosis`, `skew`), and PyTorch DataLoader generation.
3. **Multidisciplinary Satellite Lenses (`assets/satellite_lenses.png`):**
   * Comprehensive comparative matrix across **6 Satellite Modalities**: Optical RGB, Multispectral NDVI, Hyperspectral Methane, SAR Microwave Radar, Thermal IR, and RF Telemetry.
4. **Precision Agriculture & Mandi Web Scraper (`src/scrapers/mandi_scraper.py`):**
   * Web scraper for Government APMC Mandis & wholesale market spot prices (Paddy, Wheat, Onion, Cotton, Chilli).
   * Automated spatial price spread detection for commodity arbitrage.
5. **Global Import & Export Intelligence (`src/agri_analytics/global_trade.py`):**
   * Cross-border trade margin calculator accounting for FOB Export Prices, Landed CIF Prices, Ocean Freight, and Customs Tariffs.
6. **Feynman-Style Streamlit Dashboard (`app.py`):**
   * 8-Slide live interactive presentation interface featuring **"Explain Like I'm 5" (ELI5)** toggles and executive ROI calculators.

---

## 🛠️ Project Architecture

```
space_telemetry/
│
├── data/
│   ├── dataset.csv                   # Kaggle Satellite Telemetry Dataset
│   └── segments.csv                  # Segment time-series data
│
├── models/
│   └── lstm_weights.pth              # Trained PyTorch Model Checkpoint
│
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py              # Sequence tensor generator & windowing logic
│   ├── models/
│   │   ├── __init__.py
│   │   └── lstm_predictor.py         # PyTorch LSTM failure predictor
│   ├── scrapers/
│   │   ├── __init__.py
│   │   └── mandi_scraper.py         # Govt APMC Mandi Web Scraper
│   └── agri_analytics/
│       ├── __init__.py
│       ├── ndvi_engine.py            # Satellite NDVI & Regional Yield Engine
│       └── global_trade.py           # Global Import-Export Trade Engine
│
├── assets/
│   └── satellite_lenses.png          # High-Readability GenAI Infographic Poster
│
├── app.py                            # 8-Slide Feynman Streamlit Presentation Hub
├── train.py                          # PyTorch Model Training & Metric Evaluation Script
├── requirements.txt                  # Python dependencies
├── PROJECT_PROBLEM_REPORT.md         # GUVI | HCL Capstone Project Specification
└── README.md                         # Project documentation
```

---

## ⚙️ Installation & Quickstart

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/your-username/space-telemetry.git
cd space-telemetry
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python train.py
```

### 3. Launch the Streamlit Live Presentation Dashboard
```bash
streamlit run app.py
```

---

## 📊 Evaluation & Metrics Summary

| Metric | Target / Result | Rationale |
| :--- | :--- | :--- |
| **Failure Anomaly Recall** | **95.0%** | Minimizes False Negatives (high-cost SLA breaches) |
| **ROC-AUC Score** | **0.71** | Discriminative capability under severe imbalance |
| **SLA Penalty Cost Avoidance** | **$12,000 / hr** | Translates model predictions into direct business ROI |
| **False Positive Rerouting Overhead** | **$850** | Asymmetric cost ratio (~14.1 : 1) |

---

## 🏛️ Dataset Attribution & Novel Contributions

### 1. Dataset Source & Attribution
* **Original Dataset:** [`orvile/satellite-telemetry-data-anomaly-prediction`](https://www.kaggle.com/datasets/orvile/satellite-telemetry-data-anomaly-prediction)
* **License:** Creative Commons Attribution 4.0 International (CC BY 4.0).
* **Acknowledgment:** Grateful credit to Kaggle creator `@orvile` for publishing the raw satellite segment telemetry features.

### 2. Novel Engineering Contributions (Portfolio Value-Add)
This repository significantly expands upon the raw data with original engineering:
* **Asymmetric Risk & SLA Economics:** Formulated the real-world business penalty framework ($12,000/hr SLA outage vs $850 rerouting overhead).
* **3D Sequence Windowing Pipeline:** Converted static rows into `(N, 10, 6)` rolling sequence tensors.
* **PyTorch Deep Learning Engine:** Engineered the `SatelliteFailurePredictor` LSTM with `BCEWithLogitsLoss` tuned for **95% Recall**.
* **Earth Observation & Agriculture Synthesis:** Formulated the multi-lens comparison and spatial NDVI commodity arbitrage engine.
* **Live Scraper & Streamlit Hub:** Developed an APMC Mandi web scraper and an 8-slide Feynman-style interactive decision platform.

---

## 📜 License
This project is licensed under the MIT License. Telemetry dataset is sourced from Kaggle under CC BY 4.0.
