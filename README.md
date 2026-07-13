---
title: Battery SOH Dashboard
emoji: 🔋
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Battery SOH Prediction & Explainability Dashboard

[![CI](https://github.com/ZxZhang914/SOH_ML_proj/actions/workflows/ci.yml/badge.svg)](https://github.com/ZxZhang914/SOH_ML_proj/actions/workflows/ci.yml)

Predicts battery **State of Health (SOH)** from charge/discharge cycle data using XGBoost, with SHAP-based explainability. Deployed as an interactive Streamlit dashboard on Hugging Face Spaces.

**Live demo:** [huggingface.co/spaces/warrenzzx/battery-soh-dashboard](https://huggingface.co/spaces/warrenzzx/battery-soh-dashboard)

---

## Features

- **SOH prediction** from 7 cycle-level features extracted from discharge curves
- **XGBoost regressor** trained on 77 lithium-ion cells (146k cycles), cell-level train/test split
- **REST API** (FastAPI) — model served behind `/predict` and `/explain` endpoints with Pydantic request validation and auto-generated OpenAPI docs
- **SHAP explainability** — global feature importance bar chart + per-cycle waterfall plot
- **Feature trend viewer** — track how each signal evolves over the battery's lifetime
- **One-click sample data** — no upload required to try the demo

## Architecture

```
┌─────────────────────┐   HTTP    ┌──────────────────────┐
│ Streamlit dashboard │ ────────► │ FastAPI model service │
│ (port 7860, UI)     │           │ (port 8000, internal) │
└─────────────────────┘           │  XGBoost + SHAP       │
                                  └──────────────────────┘
```

The dashboard is a pure client — all inference and SHAP computation happen in the API service. Both processes run in one container (`start.sh`) since HF Spaces exposes a single port; the API stays internal on localhost. Point the dashboard at a remote API with the `SOH_API_URL` env var.

### API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness + model status |
| POST | `/predict` | SOH per cycle + EOL estimate (first cycle with SOH ≤ 0.8) |
| POST | `/explain` | SHAP values + base value per cycle |

Interactive docs at `http://localhost:8000/docs` when running locally.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"cycles": [{"v_mean": 3.5, "v_std": 0.2, "v_min": 2.1, "v_max": 4.2,
                   "i_mean": -5000, "ica_peak": 8.5, "cycle_duration_s": 3600}]}'
```

## Dataset

[HUST Battery Dataset](https://data.mendeley.com/datasets/nsc7hnsg4s/2) — 77 lithium-ion cells under varied cycling conditions (1,142–2,689 cycles per cell).

## Model Performance

| Model | RMSE | MAE |
|-------|------|-----|
| XGBoost | 0.0238 | 0.0174 |
| LSTM | 0.0094 | 0.0070 |

## Project Structure

```
SOH_ML_proj/
├── data/
│   ├── raw/              # Raw .pkl files (not tracked)
│   └── processed/        # features.csv (not tracked)
├── notebooks/
│   ├── 01_eda.ipynb      # Data loading, feature extraction, EDA
│   └── 02_modeling.ipynb # XGBoost + LSTM training + SHAP
├── src/features/
│   ├── hust_loader.py    # Load .pkl → discharge cycle DataFrames
│   └── extract.py        # Feature extraction + SOH computation
├── models/
│   ├── xgboost_soh.json  # Trained XGBoost model
│   └── scaler.pkl        # StandardScaler for LSTM features
├── api/
│   └── main.py           # FastAPI model service (/predict, /explain)
├── app/
│   ├── dashboard.py      # Streamlit dashboard (API client)
│   └── sample_data.csv   # 5-cell sample for demo
├── tests/                # pytest suite (API + feature extraction)
├── .github/workflows/
│   └── ci.yml            # CI: pytest + Docker build on every push
├── start.sh              # Launches API + dashboard in one container
├── Dockerfile
├── requirements.txt
└── requirements-dev.txt  # Test-only deps (pytest, httpx)
```

## Quickstart (local)

```bash
conda create -n sohML python=3.11 && conda activate sohML
pip install -r requirements.txt
bash start.sh
```

Then open http://localhost:7860 and click **⚡ Load sample data**.

Or run the two services separately:

```bash
uvicorn api.main:app --port 8000          # terminal 1 — model API
streamlit run app/dashboard.py            # terminal 2 — dashboard
```

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

Covers the API contract (prediction shape, SHAP additivity, input validation, model-missing 503) and the feature extraction math. The same suite runs in GitHub Actions on every push, alongside a Docker image build check.

## Reproducing the model

1. Download the [HUST dataset](https://data.mendeley.com/datasets/nsc7hnsg4s/2) `.pkl` files into `data/raw/our_data/`
2. Run `notebooks/01_eda.ipynb` → generates `data/processed/features.csv`
3. Run `notebooks/02_modeling.ipynb` → trains and saves the XGBoost model
