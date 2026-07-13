#!/usr/bin/env bash
# Launch the FastAPI model service (internal) and the Streamlit dashboard (exposed).
# HF Spaces exposes a single port, so both processes share one container.
set -e

uvicorn api.main:app --host 127.0.0.1 --port 8000 &

exec streamlit run app/dashboard.py \
    --server.port="${PORT:-7860}" \
    --server.address=0.0.0.0 \
    --server.headless=true
