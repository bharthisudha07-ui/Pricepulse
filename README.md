# 💹 PricePulse — Adaptive Dynamic Pricing & Revenue Optimization Engine

**Level:** Intermediate · **Duration:** 4–5 weeks · ★★★

AI-powered dynamic pricing for an e-commerce marketplace: predicts optimal prices from demand,
clicks, orders, inventory, competitor prices, seasonality, time of day and customer segment.

## Industry Scenario
E-commerce platforms and marketplaces face intense competition where pricing decisions must be made in milliseconds. Static pricing fails to adapt to dynamic business factors like festive demand, inventory levels, competitor actions, and time of day. Amazon reportedly changes prices millions of times per day, while Uber and Lyft utilize AI models to analyze real-time data such as weather and driver availability to adjust prices during peak times. In the airline industry, Sabre's AI-native revenue engine claims to unlock up to 3.5% more revenue by delivering the right price to the right customer at the right time, and Accelya's FLX AIViator continuously optimizes fares using live demand, competitive pricing, and customer behavior.

## Business Problem Statement
An online retail marketplace with over 50,000 SKUs is losing revenue because its static pricing strategy cannot react to real-time market conditions. Competitors adjust prices dynamically, and the marketplace experiences stockouts during high-demand periods while holding excess inventory for slow-moving products. The marketplace needs an AI-powered dynamic pricing engine that can:

- Continuously adjust product prices in real time based on evolving business signals
- Predict optimal prices using demand forecasting and competitor intelligence
- Balance revenue optimization with customer satisfaction and inventory management
- Detect flash sale patterns and apply emergency price adjustments

## Detailed Requirements
| Area | Requirement |
|---|---|
| **Data** | Click events, order history, inventory levels, competitor prices (via API), seasonal factors, customer segments |
| **Model** | Demand forecasting, price elasticity modeling, revenue optimization, real-time inference (<1 second) |
| **Performance targets** | 10–20% revenue uplift, 15% reduction in stockouts, price updates within seconds of market changes |
| **Technical stack** | Python, XGBoost, Random Forest, FastAPI, Kafka, Streamlit, Redis |
| **Deployment** | AWS EC2, S3, Lambda, CloudWatch, optional: Amazon Personalize |
| **Monitoring** | Real-time price change alerts, revenue tracking, competitor price monitoring |

## Industry Use Cases
- **E-commerce marketplaces** — dynamic product pricing (Amazon, Flipkart, Shopify)
- **Travel & hospitality** — airline ticket and hotel room pricing (Expedia, Airbnb)
- **Ride-sharing** — surge pricing during peak demand (Uber, Lyft)
- **Retail** — in-store and online price optimization (Walmart, Target)
- **SaaS** — usage-based and tiered subscription pricing

## How it is built — levels and status
| Level | Item | Where | Status |
|---|---|---|---|
| Basic (Wk 1–2) | Random Forest price regressor, feature engineering, label encoding | `src/train.py`, `src/features.py` | ✅ built & run (MAE ≈ 5.6 on simulated data) |
| Basic | Streamlit dashboard | `app/streamlit_app.py` | ✅ written (needs `pip install` to run) |
| Intermediate (Wk 3) | XGBoost upgrade, target MAE < 8 | `src/train.py` | ✅ written; trains automatically if xgboost is installed |
| Intermediate | Competitor price monitoring via REST | `src/competitor.py` | ✅ (mock fallback when `COMPETITOR_API_URL` unset) |
| Intermediate | Sliding-window demand (5-min window, 1-min slide) | `src/aggregator.py` | ✅ tested |
| Intermediate | FastAPI real-time pricing API | `api/main.py` | ✅ written |
| Advanced (Wk 4–5) | Flash-sale detection (CEP-style pattern) + emergency multiplier | `streaming/flash_sale.py` | ✅ tested (Python; see note on Flink) |
| Advanced | Stream processing with Kafka | `streaming/kafka_pipeline.py` | ⚠️ written, untested (needs a Kafka broker) |
| Advanced | Apache Flink | `docs/AWS_SETUP.md` | ⚠️ not implemented — Flink CEP is Java; logic is mirrored in Python |
| Advanced | TensorFlow baseline price model | `advanced/tf_baseline.py` | ⚠️ written, untested (needs tensorflow) |
| Advanced | Competitor blending (30% competitor / 70% ML) | `src/pricing_engine.py` | ✅ tested |
| Advanced | Inventory- and demand-based price adjustments | `src/pricing_engine.py` | ✅ tested |
| SOTA | Reinforcement learning for pricing | `advanced/rl_pricing.py` | ✅ tabular Q-learning (tested); DQN/PPO would need a deep-RL library |
| SOTA | Non-linear optimisation + ML | `advanced/optimizer.py` | ✅ tested (SciPy) |
| SOTA | LLM personalised recommendations (SAP Generative AI Hub) | `advanced/llm_recommender.py` | ⚠️ placeholder client — adapt to your deployment; output clipping tested |
| SOTA | Real-time market-trend adaptation | `advanced/market_trend.py` | ✅ tested |
| SOTA | Privacy-first engine | `advanced/privacy.py` | ✅ tested |
| Requirements | Price elasticity modeling | `src/elasticity.py` | ✅ tested |
| Requirements | Alerts, revenue tracking, Redis cache | `src/monitoring.py`, `src/cache.py` | ✅ |
| Deployment | AWS Lambda handler | `deploy/lambda_handler.py` | ⚠️ untested on AWS |

All data is **simulated** (`src/data_generator.py`, `src/events.py`), so the accuracy and uplift numbers
describe the simulation, not a real marketplace. The 10–20% uplift target is not measured here.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# optional extras: pip install -r requirements-advanced.txt

python -m src.data_generator     # simulated data
python -m src.train              # trains Random Forest (+ XGBoost), prints MAE / R2
python -m advanced.rl_pricing    # RL policy vs fixed price
pytest                           # run tests

uvicorn api.main:app --reload    # docs at http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py
```

## Pricing pipeline
`ML price → 30/70 competitor blend → inventory & demand adjustments → flash-sale multiplier → guard-rails (0.7×–1.5× base)`

## API example
```bash
curl -X POST http://127.0.0.1:8000/price -H "Content-Type: application/json" -d '{
  "product_id":"SKU-1","category":"home","season":"normal","segment":"regular",
  "base_price":120,"demand":60,"inventory":200,"hour":14,"day_of_week":2}'
```
Other endpoints: `GET /health`, `POST /event` (live orders/clicks → flash-sale detection),
`POST /demand`, `POST /sale`, `GET /metrics` (revenue uplift tracking).
`clicks` and `orders_7d` are optional in `/price`; they are estimated from demand when omitted.

## Project structure
```
pricepulse/
├── api/main.py              FastAPI backend
├── app/streamlit_app.py     dashboard (recommend / optimise / flash-sale simulation)
├── src/                     config, data, features, training, engine, elasticity, cache, monitoring
├── advanced/                optimizer, RL, TensorFlow, LLM, market trend, privacy
├── streaming/               flash-sale detector, Kafka pipeline
├── deploy/lambda_handler.py
├── docs/AWS_SETUP.md        AWS free-tier setup
├── RESOURCES.md             reference links (unverified)
└── tests/test_core.py
```

## AWS free-tier setup
EC2 (FastAPI) · S3 (models, history) · Lambda · CloudWatch (alerts) · MSK/Kafka (events) · Redis (cache).
Step-by-step in [`docs/AWS_SETUP.md`](docs/AWS_SETUP.md).

## Resources
GitHub repos, YouTube tutorials and datasets from the project brief are listed in
[`RESOURCES.md`](RESOURCES.md). They are **unverified references only** — check them yourself.
