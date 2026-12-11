"""Core pricing logic.

Pipeline: ML prediction -> competitor blend (30/70) -> inventory & demand
adjustments -> flash-sale multiplier -> guard-rails.
"""
import joblib
import pandas as pd

from .config import (XGB_MODEL_PATH, RF_MODEL_PATH, MIN_MULTIPLIER,
                     MAX_MULTIPLIER, COMPETITOR_BLEND)
from .features import load_encoders, encode


def inventory_adjustment(inventory: float, capacity: float = 500) -> float:
    """Scarce stock -> raise price; overstock -> discount."""
    ratio = inventory / capacity
    if ratio < 0.10:
        return 1.08
    if ratio < 0.20:
        return 1.04
    if ratio > 0.80:
        return 0.95
    return 1.0


def demand_adjustment(demand: float) -> float:
    """High demand -> small premium; weak demand -> small discount."""
    if demand > 100:
        return 1.05
    if demand < 20:
        return 0.95
    return 1.0


def finalize_price(ml_price: float, row: dict, blend_competitor: bool = True,
                   flash_multiplier: float = 1.0, apply_rules: bool = True) -> dict:
    base = row["base_price"]
    price = ml_price
    if blend_competitor:
        price = (1 - COMPETITOR_BLEND) * ml_price + COMPETITOR_BLEND * row["competitor_price"]
    inv_adj = dem_adj = 1.0
    if apply_rules:
        inv_adj = inventory_adjustment(row["inventory"])
        dem_adj = demand_adjustment(row["demand"])
        price *= inv_adj * dem_adj
    price *= flash_multiplier
    price = min(max(price, base * MIN_MULTIPLIER), base * MAX_MULTIPLIER)
    return {
        "ml_price": round(ml_price, 2),
        "recommended_price": round(price, 2),
        "change_pct": round((price - base) / base * 100, 2),
        "inventory_adj": inv_adj, "demand_adj": dem_adj,
        "flash_multiplier": flash_multiplier,
    }


class PricingEngine:
    def __init__(self, model: str = "xgb"):
        path = XGB_MODEL_PATH if model == "xgb" else RF_MODEL_PATH
        if not path.exists():          # fall back to whichever model was trained
            path = RF_MODEL_PATH if path == XGB_MODEL_PATH else XGB_MODEL_PATH
        self.model = joblib.load(path)
        self.encoders = load_encoders()

    def predict_ml(self, row: dict) -> float:
        X = encode(pd.DataFrame([row]), self.encoders)
        return float(self.model.predict(X)[0])

    def recommend(self, row: dict, blend_competitor: bool = True,
                  flash_multiplier: float = 1.0, apply_rules: bool = True) -> dict:
        return finalize_price(self.predict_ml(row), row, blend_competitor,
                              flash_multiplier, apply_rules)
