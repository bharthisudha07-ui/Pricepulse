"""AWS Lambda handler: batch / event-driven price recommendations.

Package the repo (plus models/) as a Lambda container image or layer.
Event: {"product_id": "...", "category": "...", "base_price": 100, ...}
"""
import json

from src.pricing_engine import PricingEngine
from src.monitoring import log_price_change
from src.competitor import get_competitor_price

_engine = None


def handler(event, context=None):
    global _engine
    if _engine is None:
        _engine = PricingEngine("xgb")
    row = {k: v for k, v in event.items() if k != "product_id"}
    row.setdefault("competitor_price",
                   get_competitor_price(event["product_id"], row["base_price"]))
    result = _engine.recommend(row)
    log_price_change(event["product_id"], result, row["competitor_price"])
    return {"statusCode": 200, "body": json.dumps(result)}
