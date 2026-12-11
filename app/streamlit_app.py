"""Streamlit dashboard: price recommendations, optimisation and flash-sale simulation."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from advanced.optimizer import optimize_price
from src.data_generator import CATEGORIES, SEASONS, SEGMENTS
from src.events import generate_event_log, generate_order_history
from src.elasticity import estimate_elasticity
from src.pricing_engine import PricingEngine
from streaming.flash_sale import FlashSaleDetector

st.set_page_config(page_title="PricePulse", page_icon="💹", layout="wide")
st.title("💹 PricePulse — Dynamic Pricing Engine")


@st.cache_resource
def load(model):
    return PricingEngine(model)


@st.cache_data
def elasticities():
    return estimate_elasticity(generate_order_history())


model_choice = st.sidebar.radio("Model", ["xgb", "rf"],
                                format_func=lambda m: "XGBoost" if m == "xgb" else "Random Forest")
try:
    engine = load(model_choice)
except FileNotFoundError:
    st.error("Models not found. Run `python -m src.train` first.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Price recommendation", "Optimisation & elasticity", "Flash-sale simulation"])

with tab1:
    c1, c2, c3 = st.columns(3)
    category = c1.selectbox("Category", list(CATEGORIES))
    season = c2.selectbox("Season", SEASONS)
    segment = c3.selectbox("Customer segment", SEGMENTS)
    base_price = c1.number_input("Base price", 1.0, 5000.0, 100.0)
    competitor = c2.number_input("Competitor price", 1.0, 5000.0, 105.0)
    demand = c3.slider("Demand (5-min window)", 0, 300, 60)
    inventory = c1.slider("Inventory", 0, 500, 120)
    hour = c2.slider("Hour of day", 0, 23, 19)
    dow = c3.slider("Day of week (0=Mon)", 0, 6, 4)
    clicks = c1.slider("Clicks (5-min window)", 0, 600, 180)
    orders_7d = c2.number_input("Orders (last 7 days)", 0, 100000, 6000)
    flash = st.checkbox("Flash sale active (x1.15 emergency multiplier)")
    row = dict(category=category, season=season, segment=segment, base_price=base_price,
               demand=demand, inventory=inventory, competitor_price=competitor,
               hour=hour, day_of_week=dow, clicks=clicks, orders_7d=orders_7d)
    if st.button("Recommend price", type="primary"):
        res = engine.recommend(row, flash_multiplier=1.15 if flash else 1.0)
        m1, m2, m3 = st.columns(3)
        m1.metric("Recommended price", f"{res['recommended_price']:.2f}", f"{res['change_pct']}%")
        m2.metric("Raw ML price", f"{res['ml_price']:.2f}")
        m3.metric("Competitor", f"{competitor:.2f}")
        st.caption(f"Inventory adj x{res['inventory_adj']} · Demand adj x{res['demand_adj']} "
                   f"· Flash x{res['flash_multiplier']}")
        if abs(res["change_pct"]) >= 15:
            st.warning("⚠️ Large price change — review before publishing.")

with tab2:
    el = elasticities()
    st.subheader("Estimated price elasticity by category")
    st.bar_chart(el)
    e = float(el.get(category, 1.2))
    unit_cost = st.number_input("Unit cost", 0.0, 5000.0, base_price * 0.6)
    ml = engine.predict_ml(row)
    opt = optimize_price(ml, base_price, demand, inventory, e, unit_cost)
    st.write(f"Profit-maximising price (elasticity {e:.2f}): **{opt['optimal_price']}** "
             f"→ {opt['expected_units']} units, profit {opt['expected_profit']}")

with tab3:
    log = generate_event_log()
    det = FlashSaleDetector()
    states = [det.update(int(r.minute), int(r.orders)) for r in log.itertuples()]
    log["flash_sale"] = [s["flash_sale"] for s in states]
    log["multiplier"] = [s["multiplier"] for s in states]
    st.line_chart(log.set_index("minute")[["orders", "clicks"]])
    st.line_chart(log.set_index("minute")["multiplier"])
    st.caption("Simulated traffic with an injected flash sale; multiplier rises while it is detected.")
