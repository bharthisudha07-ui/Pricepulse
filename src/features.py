"""Feature engineering + label encoding."""
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from .config import CATEGORICAL, FEATURES, ENCODERS_PATH


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # clicks / 7-day orders are optional at inference time: estimate when missing
    if "clicks" not in df.columns:
        df["clicks"] = (df["demand"] / 0.33).round()
    if "orders_7d" not in df.columns:
        df["orders_7d"] = (df["demand"] * 100).round()
    df["clicks"] = df["clicks"].fillna(df["demand"] / 0.33)
    df["orders_7d"] = df["orders_7d"].fillna(df["demand"] * 100)
    # click events -> orders conversion (clicks/demand are 5-minute window counts)
    df["conversion_rate"] = df["demand"] / df["clicks"].clip(lower=1)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["inventory_ratio"] = df["inventory"] / 500
    df["price_gap"] = (df["competitor_price"] - df["base_price"]) / df["base_price"]
    return df


def fit_encoders(df: pd.DataFrame) -> dict:
    encoders = {c: LabelEncoder().fit(df[c]) for c in CATEGORICAL}
    ENCODERS_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(encoders, ENCODERS_PATH)
    return encoders


def load_encoders() -> dict:
    return joblib.load(ENCODERS_PATH)


def encode(df: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    df = add_features(df)
    for c, enc in encoders.items():
        # unseen labels fall back to the first known class
        df[c] = df[c].where(df[c].isin(enc.classes_), enc.classes_[0])
        df[c] = enc.transform(df[c])
    return df[FEATURES]
