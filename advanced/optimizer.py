"""Non-linear price optimisation combined with ML.

Demand curve: D(p) = D_ml * (p / p_ref)^(-elasticity)
Objective   : maximise profit (p - cost) * min(D(p), inventory)
The ML price is the reference point p_ref and the search is bounded by guard-rails.
"""
from scipy.optimize import minimize_scalar

from src.config import MIN_MULTIPLIER, MAX_MULTIPLIER


def optimize_price(ml_price: float, base_price: float, demand: float,
                   inventory: float, elasticity: float, unit_cost: float) -> dict:
    lo, hi = base_price * MIN_MULTIPLIER, base_price * MAX_MULTIPLIER

    def units(p):
        return min(demand * (p / ml_price) ** (-elasticity), inventory)

    def neg_profit(p):
        return -((p - unit_cost) * units(p))

    res = minimize_scalar(neg_profit, bounds=(lo, hi), method="bounded")
    p = float(res.x)
    return {"optimal_price": round(p, 2), "expected_units": round(units(p), 2),
            "expected_profit": round(-res.fun, 2)}
