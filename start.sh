#!/usr/bin/env bash
# Launch the FastAPI model service (internal) and the Streamlit dashboard (exposed).
# HF Spaces exposes a single port, so both processes share one container.
set -e

# Keep native numerical libraries within the CPU/memory limits of Spaces.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

uvicorn api.main:app --host 127.0.0.1 --port 8000 &

exec streamlit run app/dashboard.py \
    --server.port="${PORT:-7860}" \
    --server.address=0.0.0.0 \
    --server.headless=true
