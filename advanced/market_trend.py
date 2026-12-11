"""Real-time market trend adaptation.

Computes a trend feature (slope of recent competitor prices, % per step) that can
be fed to the supervised model as live market intelligence, plus a damped
multiplier for use directly in the pricing pipeline.
"""
import numpy as np


def competitor_trend(prices: list, window: int = 10) -> float:
    """Return the slope of the last `window` competitor prices as a fraction of
    their mean (e.g. 0.01 = +1% per step)."""
    p = np.asarray(prices[-window:], dtype=float)
    if len(p) < 3 or p.mean() == 0:
        return 0.0
    slope = np.polyfit(np.arange(len(p)), p, 1)[0]
    return float(slope / p.mean())


def trend_multiplier(trend: float, sensitivity: float = 2.0, cap: float = 0.05) -> float:
    """Damped adjustment, capped at +/-5%."""
    return 1.0 + float(np.clip(trend * sensitivity, -cap, cap))
