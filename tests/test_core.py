from datetime import datetime, timedelta

from advanced.llm_recommender import recommend_with_llm
from advanced.market_trend import competitor_trend, trend_multiplier
from advanced.optimizer import optimize_price
from advanced.privacy import strip_pii, hash_id
from advanced.rl_pricing import train, evaluate
from src.aggregator import SlidingWindowDemand
from src.data_generator import generate
from src.elasticity import estimate_elasticity
from src.events import generate_event_log, generate_order_history
from src.features import add_features
from src.pricing_engine import finalize_price, inventory_adjustment
from streaming.flash_sale import FlashSaleDetector
import pandas as pd


def test_sliding_window_evicts_old_events():
    w = SlidingWindowDemand(5, 1)
    t0 = datetime(2026, 1, 1, 12, 0)
    w.add(10, t0)
    w.add(5, t0 + timedelta(minutes=4))
    assert w.current(t0 + timedelta(minutes=4)) == 15
    assert w.current(t0 + timedelta(minutes=6)) == 5


def test_data_and_features():
    df = add_features(generate(500))
    assert {"is_weekend", "inventory_ratio", "price_gap"} <= set(df.columns)
    assert (df["optimal_price"] > 0).all()


def test_flash_sale_detected_only_in_spike():
    log = generate_event_log(flash_start=80, flash_len=6)
    det = FlashSaleDetector()
    flags = [det.update(int(r.minute), int(r.orders))["flash_sale"] for r in log.itertuples()]
    assert not any(flags[:75])
    assert any(flags[80:90])


def test_elasticity_recovers_ordering():
    el = estimate_elasticity(generate_order_history())
    assert el["electronics"] > el["grocery"]
    assert abs(el["electronics"] - 1.6) < 0.25


def test_guard_rails_and_adjustments():
    row = dict(base_price=100, competitor_price=100, inventory=20, demand=150)
    r = finalize_price(100, row, flash_multiplier=1.25)
    assert 70 <= r["recommended_price"] <= 150
    assert inventory_adjustment(20) > 1 > inventory_adjustment(450)


def test_optimizer_within_bounds():
    o = optimize_price(100, 100, 50, 500, 1.5, 60)
    assert 70 <= o["optimal_price"] <= 150


def test_rl_beats_fixed_price():
    Q = train(episodes=3000)
    rl = evaluate(lambda s: int(Q[s].argmax()))
    fixed = evaluate(lambda s: 2)
    assert rl > fixed


def test_market_trend_direction():
    assert trend_multiplier(competitor_trend([100, 101, 102, 103, 104])) > 1
    assert trend_multiplier(competitor_trend([104, 103, 102, 101, 100])) < 1


def test_privacy():
    df = pd.DataFrame({"customer_id": ["a", "b"], "email": ["x", "y"], "segment": ["regular"] * 2})
    out = strip_pii(df)
    assert "email" not in out and "customer_id" not in out and "customer_hash" in out
    assert hash_id("a") != "a"


def test_llm_output_is_clipped():
    fake = lambda prompt: '{"multiplier": 9.0, "reason": "test"}'
    r = recommend_with_llm({"base_price": 100}, call_fn=fake)
    assert r["multiplier"] == 1.5
