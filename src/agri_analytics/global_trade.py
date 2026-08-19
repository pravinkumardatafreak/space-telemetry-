"""
Global Import & Export Trade Analytics & Cross-Border Arbitrage Engine.
Module: src/agri_analytics/global_trade.py
"""

from typing import Dict, List
import pandas as pd


class GlobalTradeEngine:
    """Calculates cross-border import/export trade margins and satellite-driven trade signals."""

    def __init__(self):
        # Database of global commodity trading corridors
        self.trade_corridors = [
            {
                "Commodity": "Rice (Basmati & Non-Basmati)",
                "Export_Country": "India",
                "Import_Country": "United Arab Emirates",
                "Export_FOB_Price": 520.0,  # $/Ton Free On Board
                "Import_CIF_Price": 710.0,  # $/Ton Cost Insurance Freight
                "Maritime_Freight": 65.0,   # $/Ton shipping
                "Import_Tariff_Pct": 5.0,   # % import duty
                "Satellite_Deficit_Signal": "High Demand (Gulf Region)"
            },
            {
                "Commodity": "Rice (Non-Basmati)",
                "Export_Country": "India",
                "Import_Country": "Nigeria",
                "Export_FOB_Price": 480.0,
                "Import_CIF_Price": 690.0,
                "Maritime_Freight": 90.0,
                "Import_Tariff_Pct": 10.0,
                "Satellite_Deficit_Signal": "Drought Yield Deficit (West Africa)"
            },
            {
                "Commodity": "Wheat",
                "Export_Country": "Australia",
                "Import_Country": "Indonesia",
                "Export_FOB_Price": 290.0,
                "Import_CIF_Price": 375.0,
                "Maritime_Freight": 35.0,
                "Import_Tariff_Pct": 0.0,
                "Satellite_Deficit_Signal": "Bumper Harvest (Australia)"
            },
            {
                "Commodity": "Soybeans",
                "Export_Country": "Brazil",
                "Import_Country": "China",
                "Export_FOB_Price": 420.0,
                "Import_CIF_Price": 540.0,
                "Maritime_Freight": 55.0,
                "Import_Tariff_Pct": 3.0,
                "Satellite_Deficit_Signal": "High Protein Demand (East Asia)"
            },
            {
                "Commodity": "Sugar (Raw)",
                "Export_Country": "India",
                "Import_Country": "Indonesia",
                "Export_FOB_Price": 510.0,
                "Import_CIF_Price": 660.0,
                "Maritime_Freight": 45.0,
                "Import_Tariff_Pct": 5.0,
                "Satellite_Deficit_Signal": "Monsoon Surplus (South Asia)"
            }
        ]

    def get_global_trade_corridors(self, commodity_filter: str = "All") -> pd.DataFrame:
        """Returns active global trade corridors with net margin calculations."""
        records = []
        for corridor in self.trade_corridors:
            if commodity_filter != "All" and commodity_filter.lower() not in corridor["Commodity"].lower():
                continue
                
            metrics = self.calculate_trade_margin(
                export_fob=corridor["Export_FOB_Price"],
                import_cif=corridor["Import_CIF_Price"],
                maritime_freight=corridor["Maritime_Freight"],
                tariff_pct=corridor["Import_Tariff_Pct"]
            )
            
            combined = {**corridor, **metrics}
            records.append(combined)
            
        df = pd.DataFrame(records)
        return df

    @staticmethod
    def calculate_trade_margin(
        export_fob: float,
        import_cif: float,
        maritime_freight: float,
        tariff_pct: float
    ) -> Dict[str, float]:
        """Calculates net cross-border export profit and tariff friction.
        
        Args:
            export_fob (float): Export price at port of origin ($/Ton)
            import_cif (float): Destination market landed price ($/Ton)
            maritime_freight (float): Ocean shipping freight ($/Ton)
            tariff_pct (float): Destination customs import duty (%)
            
        Returns:
            Dict[str, float]: Margin breakdown ($/Ton and ROI %)
        """
        tariff_cost = export_fob * (tariff_pct / 100.0)
        total_landed_cost = export_fob + maritime_freight + tariff_cost
        
        net_profit_per_ton = import_cif - total_landed_cost
        roi_pct = (net_profit_per_ton / total_landed_cost) * 100.0 if total_landed_cost > 0 else 0.0
        
        return {
            "Tariff_Cost": round(tariff_cost, 2),
            "Total_Landed_Cost": round(total_landed_cost, 2),
            "Net_Profit_Per_Ton": round(net_profit_per_ton, 2),
            "ROI_Pct": round(roi_pct, 2),
            "Is_Viable_Trade": net_profit_per_ton > 0
        }
