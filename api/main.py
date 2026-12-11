"""FastAPI backend for real-time pricing (<1s inference).

Endpoints
  GET  /health
  POST /event    - feed live click/order events (sliding window + flash-sale detection)
  POST /demand   - add demand quantity to the 5-min sliding window
  POST /price    - recommended price
  GET  /metrics  - revenue uplift tracking
"""
import time
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.aggregator import SlidingWindowDemand
from src.cache import PriceCache
from src.competitor import get_competitor_price
from src.monitoring import RevenueTracker, log_price_change
from src.pricing_engine import PricingEngine
from streaming.flash_sale import FlashSaleDetector

app = FastAPI(title="PricePulse API", version="2.0")
engine: Optional[PricingEngine] = None
cache = PriceCache(ttl_seconds=5)
tracker = RevenueTracker()
demand_windows: dict = {}
flash_detectors: dict = {}
flash_state: dict = {}


class PriceRequest(BaseModel):
    product_id: str
    category: str
    season: str = "normal"
    segment: str = "regular"
    base_price: float = Field(gt=0)
    demand: float = Field(ge=0)
    inventory: int = Field(ge=0)
    hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    competitor_price: Optional[float] = None
    clicks: Optional[float] = Field(default=None, ge=0)       # 5-min page clicks
    orders_7d: Optional[float] = Field(default=None, ge=0)    # orders in last 7 days


class DemandEvent(BaseModel):
    product_id: str
    quantity: int = 1


class StreamEvent(BaseModel):
    product_id: str
    orders: int = Field(ge=0)
    clicks: int = Field(default=0, ge=0)
    minute: Optional[int] = None      # defaults to current minute


@app.on_event("startup")
def load_model():
    global engine
    engine = PricingEngine("xgb")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/demand")
def record_demand(ev: DemandEvent):
    w = demand_windows.setdefault(ev.product_id, SlidingWindowDemand())
    w.add(ev.quantity)
    return {"product_id": ev.product_id, "window_demand": w.current()}


@app.post("/event")
def stream_event(ev: StreamEvent):
    minute = ev.minute if ev.minute is not None else int(time.time() // 60)
    det = flash_detectors.setdefault(ev.product_id, FlashSaleDetector())
    state = det.update(minute, ev.orders)
    flash_state[ev.product_id] = state
    w = demand_windows.setdefault(ev.product_id, SlidingWindowDemand())
    w.add(ev.orders)
    return state


@app.post("/price")
def price(req: PriceRequest):
    if engine is None:
        raise HTTPException(503, "Model not loaded")
    t0 = time.perf_counter()
    row = req.model_dump(exclude={"product_id"})
    if row["competitor_price"] is None:
        row["competitor_price"] = get_competitor_price(req.product_id, req.base_price)
    w = demand_windows.get(req.product_id)
    if w is not None and w.current() > 0:
        row["demand"] = float(w.current())          # live sliding-window demand
    flash = flash_state.get(req.product_id, {})
    flash_mult = flash.get("multiplier", 1.0) if flash.get("flash_sale") else 1.0

    key = f"{req.product_id}:{sorted(row.items())}:{flash_mult}"
    result = cache.get(key)
    if result is None:
        result = engine.recommend(row, flash_multiplier=flash_mult)
        cache.set(key, result)
    result = dict(result)
    result["competitor_price"] = row["competitor_price"]
    result["flash_sale"] = bool(flash.get("flash_sale"))
    result["alert"] = log_price_change(req.product_id, result, row["competitor_price"])
    result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return result


@app.post("/sale")
def record_sale(product_id: str, price: float, base_price: float, qty: int = 1):
    tracker.record_sale(product_id, price, base_price, qty)
    return {"revenue_uplift_pct": tracker.uplift_pct()}


@app.get("/metrics")
def metrics():
    return {"revenue_uplift_pct": tracker.uplift_pct(),
            "tracked_products": len(tracker.revenue)}
