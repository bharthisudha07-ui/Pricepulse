"""Simulated click events + order history (with price-dependent quantity).

Customer identifiers are hashed at creation (privacy-first, see advanced/privacy.py).
"""
import numpy as np
import pandas as pd

from .config import DATA_DIR

# true price elasticity per category (used only to simulate data)
TRUE_ELASTICITY = {"electronics": 1.6, "fashion": 1.2, "home": 1.0,
                   "grocery": 0.5, "toys": 1.3, "beauty": 0.9}
BASE_PRICE = {"electronics": 400, "fashion": 60, "home": 120,
              "grocery": 15, "toys": 45, "beauty": 35}


def generate_order_history(n: int = 20000, seed: int = 7) -> pd.DataFrame:
    """Orders where quantity falls as price rises: q = q0 * (price/base)^-e."""
    rng = np.random.default_rng(seed)
    cats = rng.choice(list(TRUE_ELASTICITY), n)
    base = np.array([BASE_PRICE[c] for c in cats], dtype=float)
    mult = rng.uniform(0.7, 1.4, n)
    price = base * mult
    e = np.array([TRUE_ELASTICITY[c] for c in cats])
    q = rng.poisson(30 * mult ** (-e))
    return pd.DataFrame({
        "category": cats, "base_price": base, "price": price.round(2),
        "quantity": q,
    })


def generate_event_log(minutes: int = 120, seed: int = 11,
                       flash_start: int = 80, flash_len: int = 6) -> pd.DataFrame:
    """Per-minute click/order events for one product with an injected flash sale.

    Returns columns: minute, clicks, orders. Orders spike during the flash window.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(minutes)
    clicks = rng.poisson(40, minutes)
    orders = rng.poisson(4, minutes)
    spike = (t >= flash_start) & (t < flash_start + flash_len)
    clicks = np.where(spike, clicks * 4, clicks)
    orders = np.where(spike, orders * 8, orders)
    return pd.DataFrame({"minute": t, "clicks": clicks, "orders": orders})
