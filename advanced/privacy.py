"""Privacy-first helpers: the pricing engine never needs personal data.

- Customer IDs are replaced with salted one-way hashes.
- Only coarse customer *segments* (budget / regular / premium) reach the model.
- Segments with fewer than k customers are merged (k-anonymity style).
"""
import hashlib
import os

import pandas as pd

SALT = os.getenv("PRICEPULSE_SALT", "change-me")
PII_COLUMNS = ["name", "email", "phone", "address", "ip_address", "customer_id"]


def hash_id(raw_id: str) -> str:
    return hashlib.sha256(f"{SALT}:{raw_id}".encode()).hexdigest()[:16]


def strip_pii(df: pd.DataFrame) -> pd.DataFrame:
    """Hash customer_id (if present) and drop other direct identifiers."""
    df = df.copy()
    if "customer_id" in df.columns:
        df["customer_hash"] = df["customer_id"].astype(str).map(hash_id)
    return df.drop(columns=[c for c in PII_COLUMNS if c in df.columns])


def enforce_min_segment_size(df: pd.DataFrame, col: str = "segment",
                             k: int = 20, fallback: str = "regular") -> pd.DataFrame:
    df = df.copy()
    counts = df[col].value_counts()
    small = counts[counts < k].index
    df.loc[df[col].isin(small), col] = fallback
    return df
