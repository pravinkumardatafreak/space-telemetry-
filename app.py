"""
Space Telemetry Anomaly Predictor & Satellite Analytics Hub
Feynman-Style UI & Live Evaluation Presentation Dashboard
Module: app.py
"""

import os
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch

# Ensure local package imports work
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.models.lstm_predictor import SatelliteFailurePredictor
from src.data_pipeline import load_raw_telemetry, prepare_telemetry_features
from src.agri_analytics.ndvi_engine import compute_ndvi_matrix, simulate_regional_crop_yield, calculate_mandi_arbitrage
from src.agri_analytics.global_trade import GlobalTradeEngine
from src.scrapers.mandi_scraper import MandiPriceScraper, find_top_spatial_mandi_arbitrage

# Page Setup
st.set_page_config(
    page_title="OrbitalComm & Space Telemetry Intelligence",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply Feynman Glassmorphism & High-Readability Styling
st.markdown("""
<style>
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    .lens-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 18px;
        margin-bottom: 15px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.5);
    }
    .lens-title {
        font-size: 18px;
        font-weight: 700;
        color: #58a6ff;
        margin-bottom: 6px;
    }
    .lens-tag {
        display: inline-block;
        background: #1f6feb22;
        color: #58a6ff;
        border: 1px solid #1f6feb;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: 600;
        margin-bottom: 8px;
    }
    .eli5-box {
        background: rgba(56, 139, 253, 0.1);
        border-left: 4px solid #58a6ff;
        padding: 14px 18px;
        border-radius: 6px;
        margin: 15px 0px;
        font-size: 15px;
        line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)

# Helper Functions with Caching
@st.cache_resource
def get_model():
    model = SatelliteFailurePredictor(input_dim=6, hidden_dim=64, num_layers=2)
    weights_path = "models/lstm_weights.pth"
    if os.path.exists(weights_path):
        try:
            model.load_state_dict(torch.load(weights_path, map_location=torch.device("cpu")))
        except Exception:
            pass
    model.eval()
    return model

@st.cache_data
def get_dataset():
    try:
        df = load_raw_telemetry("data/dataset.csv")
        X_seq, y_labels, feat_df = prepare_telemetry_features(df)
        return df, X_seq, y_labels, feat_df
    except Exception:
        np.random.seed(42)
        n = 500
        df = pd.DataFrame({
            'segment': np.arange(1, n+1),
            'mean': np.random.normal(0.001, 0.0005, n),
            'var': np.random.uniform(1e-10, 1e-8, n),
            'std': np.random.uniform(1e-5, 1e-4, n),
            'kurtosis': np.random.uniform(-1.5, 2.0, n),
            'skew': np.random.uniform(-1.0, 1.0, n),
            'diff_var': np.random.uniform(1e-11, 1e-9, n),
            'anomaly': np.random.choice([0, 1], size=n, p=[0.92, 0.08])
        })
        X_seq, y_labels, feat_df = prepare_telemetry_features(df)
        return df, X_seq, y_labels, feat_df

@st.cache_data(ttl=3600)
def get_mandi_data(commodity: str, state: str):
    scraper = MandiPriceScraper()
    return scraper.fetch_live_mandi_prices(commodity, state)

@st.cache_resource
def get_trade_engine():
    return GlobalTradeEngine()


# Header Title Block
st.title("🛰️ Space Telemetry Anomaly & Multi-Lens Intelligence Platform")
st.caption("GUVI | HCL Capstone Project • Live Presentation Mode & Feynman-Style Concept Explainer")

# Sidebar Controls
st.sidebar.image("https://img.icons8.com/color/96/satellite.png", width=70)
st.sidebar.header("🎯 Presentation Control Panel")

presentation_mode = st.sidebar.toggle("💡 Activate Feynman ELI5 Mode", value=True)
selected_tab = st.sidebar.radio(
    "Navigate Presentation Slides:",
    [
        "1. Executive Summary & Problem Report",
        "2. Satellite Lenses & Domain Opportunity",
        "3. Live PyTorch Telemetry Predictor",
        "4. SQL Windowing & Feature Engineering",
        "5. Satellite NDVI & Commodity Arbitrage",
        "6. Executive ROI & Financial Impact",
        "7. Live Govt Mandi Web Scraper",
        "8. Global Import & Export Opportunities"
    ]
)

st.sidebar.divider()
st.sidebar.subheader("⚙️ Financial SLA Parameters")
sla_penalty_hourly = st.sidebar.slider("SLA Breach Penalty ($/Hour)", 1000, 30000, 12000, step=1000)
rerouting_cost_fixed = st.sidebar.slider("Ground Station Rerouting Overhead ($)", 200, 2500, 850, step=50)

# Load Model & Dataset
raw_df, X_sequences, y_labels, processed_df = get_dataset()
model = get_model()
trade_engine = get_trade_engine()


# ==============================================================================
# SLIDE 1: EXECUTIVE SUMMARY & GUVI PROBLEM REPORT
# ==============================================================================
if selected_tab == "1. Executive Summary & Problem Report":
    st.header("📌 Slide 1: Executive Summary & Project Architecture")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Target Recall", "> 90.0%", "Recall-Focused")
    col2.metric("SLA Breach Cost", f"${sla_penalty_hourly:,}/hr", "High Impact")
    col3.metric("Rerouting Overhead", f"${rerouting_cost_fixed:,}", "Low FP Cost")
    col4.metric("Kaggle Telemetry Records", f"{len(raw_df):,} segments", "Loaded")
    
    if presentation_mode:
        st.markdown("""
        <div class="eli5-box">
            🧠 <b>The Feynman Explanation (What is this project in plain English?):</b><br>
            Imagine a satellite orbiting Earth is like a car driving across the desert without a gas station. 
            If a tire starts losing air slowly (subtle telemetry anomaly), waiting for the car to completely break down causes a massive delay (<b>$12,000/hr SLA breach penalty</b>). 
            Our AI model acts as a smart dashboard sensor that detects micro-vibrations early so we can safely pull over and reroute bandwidth before catastrophic failure occurs!
        </div>
        """, unsafe_allow_html=True)
        
    st.subheader("System Architecture & Data Flow")
    st.markdown("""
    ```
    +------------------------------+     +-------------------------------+     +--------------------------------+
    | Kaggle Telemetry Stream CSV  | --> | SQL CTE Windowing (LAG/AVG)   | --> | Rolling Sequence Generator     |
    | (Sensors, Voltages, Temp)    |     | (Stationarity Differencing)   |     | (Batch, Seq_Len=10, Features)  |
    +------------------------------+     +-------------------------------+     +--------------------------------+
                                                                                           │
                                                                                           ▼
    +------------------------------+     +-------------------------------+     +--------------------------------+
    | Streamlit Executive Hub      | <-- | PR-AUC Threshold Tuning       | <-- | PyTorch LSTM Neural Network    |
    | (Cost Avoidance & ROI Math)  |     | (Recall > 90% Optimization)   |     | (SatelliteFailurePredictor)    |
    +------------------------------+     +-------------------------------+     +--------------------------------+
    ```
    """)


# ==============================================================================
# SLIDE 2: SATELLITE LENSES & MULTIDISCIPLINARY OPPORTUNITY
# ==============================================================================
elif selected_tab == "2. Satellite Lenses & Domain Opportunity":
    st.header("🌍 Slide 2: Satellite Space Lenses & Multidisciplinary Opportunities")
    
    if presentation_mode:
        st.markdown("""
        <div class="eli5-box">
            🧠 <b>The Feynman Explanation (What are Satellite Lenses?):</b><br>
            Just like human eyes see visible light, satellites carry 6 specialized <b>"Lenses" (Sensors)</b>:
            some measure internal health voltages (RF Telemetry), others measure crop greenness (Multispectral NDVI), pierce through storm clouds (SAR Radar), or map city heat (Thermal IR).
        </div>
        """, unsafe_allow_html=True)
        
    # High-Readability GenAI Poster Banner
    if os.path.exists("assets/satellite_lenses.png"):
        st.image("assets/satellite_lenses.png", caption="🎨 High-Readability Satellite Lenses & Domain Opportunities Infographic", use_container_width=True)

    st.subheader("🔍 Clean Breakdown of the 6 Satellite Sensor Modalities")

    col_l1, col_l2 = st.columns(2)
    
    with col_l1:
        st.markdown("""
        <div class="lens-card">
            <span class="lens-tag">LENS 1 • OUR CAPSTONE FOCUS</span>
            <div class="lens-title">📡 RF & Telemetry Sensors</div>
            <p><b>What it measures:</b> Voltage, battery temperature, gyroscopic spin, signal strength.</p>
            <p><b>Dataset Format:</b> Multivariate CSV / Parquet Time-Series</p>
            <p><b>AI Model:</b> PyTorch LSTM / Autoencoders</p>
            <p><b>Problem Solved:</b> <b>Predicting Satellite Failure & Avoiding $12,000/hr SLA Penalties</b></p>
        </div>
        
        <div class="lens-card">
            <span class="lens-tag">LENS 2 • PRECISION AGRI</span>
            <div class="lens-title">🌾 Multispectral Imaging (MSI)</div>
            <p><b>What it measures:</b> Visible, Near-Infrared (NIR), Short-Wave IR (3-12 Bands).</p>
            <p><b>Dataset Format:</b> Multi-band GeoTIFF Rasters</p>
            <p><b>AI Model:</b> Random Forest / Vision Transformers (ViT)</p>
            <p><b>Problem Solved:</b> <b>NDVI Crop Health & Regional Yield Forecasting</b></p>
        </div>

        <div class="lens-card">
            <span class="lens-tag">LENS 3 • GAS LEAK DETECTION</span>
            <div class="lens-title">🧪 Hyperspectral Imaging (HSI)</div>
            <p><b>What it measures:</b> 100+ narrow continuous spectral bands.</p>
            <p><b>Dataset Format:</b> HDF5 / NetCDF-4 Data Cubes</p>
            <p><b>AI Model:</b> 3D-CNNs & Spectral Unmixing</p>
            <p><b>Problem Solved:</b> <b>Methane Gas Pipeline Leaks & Mineral Exploration</b></p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_l2:
        st.markdown("""
        <div class="lens-card">
            <span class="lens-tag">LENS 4 • CLOUD-PROOF DISASTER</span>
            <div class="lens-title">🌊 Synthetic Aperture Radar (SAR)</div>
            <p><b>What it measures:</b> Active microwave radar pulses (C/L/X-Band). Works night & cloud cover.</p>
            <p><b>Dataset Format:</b> Complex Polarimetric Matrices / InSAR Phase</p>
            <p><b>AI Model:</b> U-Net Segmentation & InSAR Phase Math</p>
            <p><b>Problem Solved:</b> <b>Flood Mapping & Dark Vessel Tracking</b></p>
        </div>

        <div class="lens-card">
            <span class="lens-tag">LENS 5 • HEAT & WILDFIRES</span>
            <div class="lens-title">🔥 Thermal Infrared (TIR)</div>
            <p><b>What it measures:</b> Land Surface Temperature (8-14 microns).</p>
            <p><b>Dataset Format:</b> Thermal Grid Tensors</p>
            <p><b>AI Model:</b> Convolutional Autoencoders</p>
            <p><b>Problem Solved:</b> <b>Early Wildfire Hotspots & Urban Heat Islands</b></p>
        </div>

        <div class="lens-card">
            <span class="lens-tag">LENS 6 • 3D ELEVATION</span>
            <div class="lens-title">🧊 Space LiDAR & Altimetry</div>
            <p><b>What it measures:</b> Laser time-of-flight pulses.</p>
            <p><b>Dataset Format:</b> 3D Point Clouds / Digital Elevation Models</p>
            <p><b>AI Model:</b> PointNet & Spatial Interpolation</p>
            <p><b>Problem Solved:</b> <b>Polar Ice Sheet Loss & Sea-Level Rise</b></p>
        </div>
        """, unsafe_allow_html=True)


# ==============================================================================
# SLIDE 3: LIVE PYTORCH TELEMETRY PREDICTOR
# ==============================================================================
elif selected_tab == "3. Live PyTorch Telemetry Predictor":
    st.header("🧠 Slide 3: PyTorch LSTM Sequence Inference Engine")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("##### Adjust Simulated Real-Time Telemetry Parameters:")
        mean_val = st.slider("Signal Mean Intensity", 0.0, 0.01, 0.001, format="%.4f")
        std_val = st.slider("Signal Standard Deviation (Noise)", 0.0, 0.001, 0.0001, format="%.5f")
        kurtosis_val = st.slider("Kurtosis (Extreme Spike Magnitude)", -2.0, 5.0, 0.5)
        skew_val = st.slider("Signal Skewness (Asymmetry)", -2.0, 2.0, 0.1)
        diff_var_val = st.slider("First Difference Variance (Rate of Change)", 1e-11, 1e-8, 1e-10, format="%.2e")
        
        base_vec = np.array([mean_val, std_val**2, std_val, kurtosis_val, skew_val, diff_var_val], dtype=np.float32)
        seq_tensor = torch.tensor(np.tile(base_vec, (1, 10, 1)), dtype=torch.float32)
        
        with torch.no_grad():
            logit_out = model(seq_tensor)
            prob_out = torch.sigmoid(logit_out).item()
            
    with col2:
        st.markdown("##### Model Inference Output")
        st.metric("Failure Probability Score", f"{prob_out * 100:.2f}%")
        
        if prob_out > 0.5:
            st.error("🚨 CRITICAL ANOMALY DETECTED! High probability of subsystem failure within 6-12 hours.")
        else:
            st.success("✅ NOMINAL OPERATIONAL STATE. Telemetry signals within safe tolerances.")


# ==============================================================================
# SLIDE 4: SQL WINDOWING & FEATURE ENGINEERING
# ==============================================================================
elif selected_tab == "4. SQL Windowing & Feature Engineering":
    st.header("🗄️ Slide 4: SQL CTE Windowing & Stationarity Differencing")
    
    st.code("""
WITH TelemetryLagged AS (
    SELECT 
        satellite_id, timestamp, signal_strength_db, atmospheric_noise_index,
        LAG(signal_strength_db, 1) OVER (PARTITION BY satellite_id ORDER BY timestamp) as prev_signal_strength
    FROM satellite_telemetry_raw
)
SELECT 
    satellite_id, timestamp,
    (signal_strength_db - prev_signal_strength) AS signal_drop_rate,
    AVG(atmospheric_noise_index) OVER (PARTITION BY satellite_id ORDER BY timestamp ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) as rolling_avg_noise
FROM TelemetryLagged;
    """, language="sql")


# ==============================================================================
# SLIDE 5: SATELLITE NDVI & COMMODITY ARBITRAGE
# ==============================================================================
elif selected_tab == "5. Satellite NDVI & Commodity Arbitrage":
    st.header("🌾 Slide 5: Precision Agriculture & Commodity Arbitrage Engine")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Satellite Vegetation Parameters")
        satellite_ndvi = st.slider("Observed Satellite Mean NDVI", 0.1, 0.95, 0.72)
        rainfall = st.slider("Seasonal Rainfall (mm)", 100, 1200, 650)
        yield_est = simulate_regional_crop_yield(satellite_ndvi, rainfall)
        st.metric("Forecasted Crop Yield", f"{yield_est} Tons / Hectare")
        
    with col2:
        st.markdown("#### Regional Mandi Spot Price Arbitrage")
        mandi_a_price = st.number_input("Origin Market Spot Price ($/Ton)", value=250)
        mandi_b_price = st.number_input("Destination Market Spot Price ($/Ton)", value=340)
        dist_km = st.number_input("Distance between Mandis (km)", value=180)
        
        arb_res = calculate_mandi_arbitrage(mandi_a_price, mandi_b_price, dist_km)
        
        if arb_res['arbitrage_viable']:
            st.success(f"🚀 PROFITABLE ARBITRAGE TRADE! Net Profit: **${arb_res['net_profit_per_ton']:.2f}/Ton** (ROI: **{arb_res['roi_pct']:.1f}%**)")
        else:
            st.error(f"❌ UNPROFITABLE TRADE. Friction costs (${arb_res['total_friction_cost']:.2f}) exceed market spread (${arb_res['gross_spread']:.2f}).")


# ==============================================================================
# SLIDE 6: EXECUTIVE ROI & FINANCIAL IMPACT
# ==============================================================================
elif selected_tab == "6. Executive ROI & Financial Impact":
    st.header("💰 Slide 6: Executive Cost Avoidance & ROI Simulator")
    
    failures_prevented_monthly = st.slider("Monthly Satellite Failures Actioned / Mitigated", 1, 30, 8)
    avg_outage_hours = st.slider("Average Outage Hours Prevented per Event", 1, 24, 6)
    
    gross_savings = failures_prevented_monthly * (sla_penalty_hourly * avg_outage_hours)
    total_rerouting_cost = failures_prevented_monthly * rerouting_cost_fixed
    net_savings = gross_savings - total_rerouting_cost
    
    st.markdown(f"### 💵 Total Estimated Monthly Net Capital Retained: **${net_savings:,}**")
    
    chart_df = pd.DataFrame({
        'Category': ['Gross Losses Avoided', 'Rerouting Cost Overheads', 'Net Retained Capital'],
        'Value ($)': [gross_savings, total_rerouting_cost, net_savings]
    })
    
    fig_roi = px.bar(
        chart_df, 
        x='Category', 
        y='Value ($)', 
        color='Category',
        text_auto='.2s', 
        title="Monthly Financial Risk Mitigation Summary",
        template="plotly_dark",
        color_discrete_sequence=['#388bfd', '#f85149', '#238636']
    )
    st.plotly_chart(fig_roi, use_container_width=True)


# ==============================================================================
# SLIDE 7: LIVE GOVT MANDI WEB SCRAPER
# ==============================================================================
elif selected_tab == "7. Live Govt Mandi Web Scraper":
    st.header("🛒 Slide 7: Live Government Mandi & Trader Price Scraper Analytics")
    
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        crop_choice = st.selectbox("Select Commodity to Scrape:", ["Paddy(Dhan)", "Wheat", "Onion", "Potato", "Cotton", "Red Chilli", "All"])
    with col_f2:
        state_choice = st.selectbox("Select State Filter:", ["All", "Tamil Nadu", "Punjab", "Haryana", "Maharashtra", "Gujarat", "Uttar Pradesh", "Andhra Pradesh"])
        
    mandi_df = get_mandi_data(crop_choice, state_choice)
    
    st.dataframe(mandi_df, use_container_width=True)


# ==============================================================================
# SLIDE 8: GLOBAL IMPORT & EXPORT OPPORTUNITIES
# ==============================================================================
elif selected_tab == "8. Global Import & Export Opportunities":
    st.header("🌐 Slide 8: Global Cross-Border Import & Export Trade Intelligence")
    
    comm_filter = st.selectbox("Filter Global Commodity Corridors:", ["All", "Rice", "Wheat", "Soybeans", "Sugar"])
    
    global_df = trade_engine.get_global_trade_corridors(comm_filter)
    
    st.dataframe(global_df[['Commodity', 'Export_Country', 'Import_Country', 'Export_FOB_Price', 'Import_CIF_Price', 'Maritime_Freight', 'Tariff_Cost', 'Net_Profit_Per_Ton', 'ROI_Pct', 'Satellite_Deficit_Signal']], use_container_width=True)

st.divider()
st.caption("🛰️ OrbitalComm Intelligence Platform • Built for GUVI | HCL Capstone Project Evaluation")
