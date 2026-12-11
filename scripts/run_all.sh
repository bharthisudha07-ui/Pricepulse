#!/usr/bin/env bash
# Usage: bash scripts/run_all.sh
python -m src.data_generator
python -m src.train
echo "Start API:       uvicorn api.main:app --reload"
echo "Start dashboard: streamlit run app/streamlit_app.py"
