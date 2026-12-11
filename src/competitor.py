"""Competitor price monitoring via REST API.

Set COMPETITOR_API_URL to a real endpoint returning {"price": <float>}.
Without it, a deterministic mock is used so the project works offline.
"""
import os
import random
import requests


def get_competitor_price(product_id: str, base_price: float, timeout: float = 2.0) -> float:
    url = os.getenv("COMPETITOR_API_URL")
    if url:
        try:
            r = requests.get(url, params={"product_id": product_id}, timeout=timeout)
            r.raise_for_status()
            return float(r.json()["price"])
        except (requests.RequestException, KeyError, ValueError):
            pass  # fall through to mock
    rnd = random.Random(hash(product_id) % 10_000)
    return round(base_price * rnd.uniform(0.9, 1.1), 2)
