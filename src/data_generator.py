"""Generate simulated e-commerce pricing data.

Covers every data requirement of the project:
  * click events        -> `clicks`            (product page clicks, 5-min window)
  * order history       -> `demand`            (orders, 5-min window)
                           `orders_7d`         (orders over the last 7 days)
  * inventory levels    -> `inventory`
  * competitor prices   -> `competitor_price`
  * seasonal factors    -> `season`, `hour`, `day_of_week`
  * customer segments   -> `segment`

The 'optimal_price' target comes from a hidden business rule plus noise, so the
models have a real signal to learn.
"""
import numpy as np
import pandas as pd
from .config import DATA_PATH

CATEGORIES = {"electronics": 400, "fashion": 60, "home": 120,
              "grocery": 15, "toys": 45, "beauty": 35}
SEASONS = ["normal", "festive", "summer", "winter"]
SEGMENTS = ["budget", "regular", "premium"]
SEASON_FACTOR = {"normal": 1.0, "festive": 1.12, "summer": 1.03, "winter": 1.02}
SEGMENT_FACTOR = {"budget": 0.95, "regular": 1.0, "premium": 1.08}
SEGMENT_CONV = {"budget": 0.28, "regular": 0.33, "premium": 0.38}


def generate(n: int = 20000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cat = rng.choice(list(CATEGORIES), n)
    base = np.array([CATEGORIES[c] for c in cat]) * rng.uniform(0.7, 1.3, n)
    season = rng.choice(SEASONS, n, p=[0.5, 0.2, 0.15, 0.15])
    segment = rng.choice(SEGMENTS, n, p=[0.3, 0.5, 0.2])
    hour = rng.integers(0, 24, n)
    dow = rng.integers(0, 7, n)

    # --- click events (page clicks in a 5-minute window)
    peak = np.where((hour >= 18) & (hour <= 22), 1.3, 1.0)
    clicks = rng.poisson(150, n) * np.where(season == "festive", 1.6, 1.0) * peak
    # --- order history: orders in the window, plus the last-7-day total
    conv = np.array([SEGMENT_CONV[s] for s in segment]) * rng.uniform(0.8, 1.2, n)
    demand = np.round(clicks * conv)
    orders_7d = np.round(demand * rng.uniform(80, 120, n))

    inventory = rng.integers(5, 500, n)
    competitor = base * rng.uniform(0.85, 1.15, n)

    inv_ratio = inventory / 500
    demand_pressure = np.clip((demand - 50) / 100, -0.3, 0.5)
    conv_pressure = np.clip((demand / np.maximum(clicks, 1) - 0.33) / 0.5, -0.1, 0.2)
    scarcity = np.clip(0.3 - inv_ratio, 0, 0.3)       # low stock -> raise price
    overstock = np.clip(inv_ratio - 0.7, 0, 0.3)      # high stock -> discount
    comp_pull = 0.25 * (competitor - base) / base

    mult = (np.array([SEASON_FACTOR[s] for s in season])
            * np.array([SEGMENT_FACTOR[s] for s in segment])
            * (1 + demand_pressure + conv_pressure + scarcity - overstock + comp_pull))
    optimal = base * mult * rng.normal(1, 0.015, n)

    return pd.DataFrame({
        "category": cat, "season": season, "segment": segment,
        "base_price": base.round(2), "clicks": clicks.round(0),
        "demand": demand, "orders_7d": orders_7d,
        "inventory": inventory, "competitor_price": competitor.round(2),
        "hour": hour, "day_of_week": dow, "optimal_price": optimal.round(2),
    })


if __name__ == "__main__":
    df = generate()
    DATA_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(df)} rows to {DATA_PATH}")
