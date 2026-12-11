"""Price elasticity modeling via log-log regression: ln(q) = a - e * ln(price/base)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def estimate_elasticity(df: pd.DataFrame, group_col: str = "category") -> pd.Series:
    out = {}
    for g, d in df[df["quantity"] > 0].groupby(group_col):
        x = np.log(d["price"] / d["base_price"]).to_numpy().reshape(-1, 1)
        y = np.log(d["quantity"]).to_numpy()
        out[g] = -LinearRegression().fit(x, y).coef_[0]   # positive = elastic
    return pd.Series(out, name="elasticity").sort_values(ascending=False)
