"""
Satellite NDVI & Agricultural Commodity Arbitrage Analytics Engine.
Module: src/agri_analytics/ndvi_engine.py
"""

import numpy as np
import pandas as pd


def compute_ndvi_matrix(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """Computes Normalized Difference Vegetation Index (NDVI) matrix.
    
    Formula: NDVI = (NIR - Red) / (NIR + Red)
    """
    denom = nir + red
    denom[denom == 0] = 1e-6
    ndvi = (nir - red) / denom
    return np.clip(ndvi, -1.0, 1.0)


def simulate_regional_crop_yield(
    avg_ndvi: float,
    rainfall_mm: float,
    baseline_yield_tons_per_ha: float = 4.5
) -> float:
    """Estimates crop yield output based on satellite NDVI and precipitation metrics.
    
    Args:
        avg_ndvi (float): Mean satellite NDVI (0.0 to 1.0)
        rainfall_mm (float): Seasonal rainfall in millimeters
        baseline_yield_tons_per_ha (float): Baseline normal yield
        
    Returns:
        float: Forecasted yield in tons per hectare
    """
    # NDVI health scaling factor
    health_factor = np.clip(avg_ndvi / 0.75, 0.4, 1.3)
    # Rainfall adequacy factor
    rain_factor = np.clip(rainfall_mm / 600.0, 0.5, 1.2)
    
    predicted_yield = baseline_yield_tons_per_ha * health_factor * rain_factor
    return round(float(predicted_yield), 2)


def calculate_mandi_arbitrage(
    mandi_a_price: float,
    mandi_b_price: float,
    distance_km: float,
    freight_rate_per_km_ton: float = 4.5,
    spoilage_pct: float = 1.5
) -> dict:
    """Calculates spatial commodity price arbitrage opportunity between two regional markets (Mandis).
    
    Args:
        mandi_a_price (float): Commodity spot price in Market A ($/ton or Rs/quintal)
        mandi_b_price (float): Commodity spot price in Market B
        distance_km (float): Transport distance in kilometers
        freight_rate_per_km_ton (float): Logistics cost rate per km per ton
        spoilage_pct (float): Estimated in-transit crop spoilage percentage
        
    Returns:
        dict: Arbitrage financial metrics
    """
    gross_spread = mandi_b_price - mandi_a_price
    transport_cost = distance_km * freight_rate_per_km_ton
    spoilage_cost = mandi_a_price * (spoilage_pct / 100.0)
    
    total_friction_cost = transport_cost + spoilage_cost
    net_profit = gross_spread - total_friction_cost
    roi_pct = (net_profit / (mandi_a_price + total_friction_cost)) * 100.0 if (mandi_a_price + total_friction_cost) > 0 else 0.0
    
    return {
        "gross_spread": round(gross_spread, 2),
        "transport_cost": round(transport_cost, 2),
        "spoilage_cost": round(spoilage_cost, 2),
        "total_friction_cost": round(total_friction_cost, 2),
        "net_profit_per_ton": round(net_profit, 2),
        "roi_pct": round(roi_pct, 2),
        "arbitrage_viable": net_profit > 0
    }
