"""Central configuration for PricePulse."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_PATH = DATA_DIR / "pricing_data.csv"
RF_MODEL_PATH = ROOT / "models" / "rf_model.joblib"
XGB_MODEL_PATH = ROOT / "models" / "xgb_model.joblib"
ENCODERS_PATH = ROOT / "models" / "encoders.joblib"

CATEGORICAL = ["category", "season", "segment"]
NUMERIC = ["base_price", "clicks", "demand", "orders_7d", "conversion_rate",
           "inventory", "competitor_price", "hour", "day_of_week",
           "is_weekend", "inventory_ratio", "price_gap"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "optimal_price"

# Business guard-rails
MIN_MULTIPLIER = 0.7   # never go below 70% of base price
MAX_MULTIPLIER = 1.5   # never go above 150% of base price
COMPETITOR_BLEND = 0.3  # 30% competitor, 70% ML (spec: advanced level)

# Rule-based adjustments (advanced level)
FLASH_MAX_MULTIPLIER = 1.25
ALERT_THRESHOLD_PCT = 15.0
