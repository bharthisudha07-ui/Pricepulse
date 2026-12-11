"""Price-change alerts, revenue tracking, competitor monitoring.

Logs are JSON lines on stdout - on AWS they land in CloudWatch Logs automatically
(Lambda) or via the CloudWatch agent (EC2).
"""
import json
import logging
from collections import defaultdict

from .config import ALERT_THRESHOLD_PCT

logger = logging.getLogger("pricepulse")
logging.basicConfig(level=logging.INFO, format="%(message)s")


class RevenueTracker:
    def __init__(self):
        self.revenue = defaultdict(float)
        self.baseline_revenue = defaultdict(float)

    def record_sale(self, product_id: str, price: float, base_price: float, qty: int = 1):
        self.revenue[product_id] += price * qty
        self.baseline_revenue[product_id] += base_price * qty

    def uplift_pct(self) -> float:
        base = sum(self.baseline_revenue.values())
        return round((sum(self.revenue.values()) / base - 1) * 100, 2) if base else 0.0


def log_price_change(product_id: str, result: dict, competitor_price: float) -> bool:
    alert = abs(result["change_pct"]) >= ALERT_THRESHOLD_PCT
    payload = {"event": "price_change", "product_id": product_id,
               "price": result["recommended_price"], "change_pct": result["change_pct"],
               "competitor_price": competitor_price, "alert": alert}
    (logger.warning if alert else logger.info)(json.dumps(payload))
    return alert
