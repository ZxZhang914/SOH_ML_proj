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

Predicts battery **State of Health (SOH)** from charge/discharge cycle data using XGBoost, with SHAP-based explainability. Deployed as an interactive Streamlit dashboard on Hugging Face Spaces.

**Live demo:** [huggingface.co/spaces/warrenzzx/battery-soh-dashboard](https://huggingface.co/spaces/warrenzzx/battery-soh-dashboard)

---

## Features

- **SOH prediction** from 7 cycle-level features extracted from discharge curves
- **XGBoost regressor** trained on 77 lithium-ion cells (146k cycles), cell-level train/test split
- **SHAP explainability** — global feature importance bar chart + per-cycle waterfall plot
- **Feature trend viewer** — track how each signal evolves over the battery's lifetime
- **One-click sample data** — no upload required to try the demo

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
├── app/
│   ├── dashboard.py      # Streamlit dashboard
│   └── sample_data.csv   # 5-cell sample for demo
├── Dockerfile
└── requirements.txt
```

## Quickstart (local)

```bash
conda create -n sohML python=3.11 && conda activate sohML
pip install -r requirements.txt
streamlit run app/dashboard.py
```

Then open http://localhost:8501 and click **⚡ Load sample data**.

## Reproducing the model

1. Download the [HUST dataset](https://data.mendeley.com/datasets/nsc7hnsg4s/2) `.pkl` files into `data/raw/our_data/`
2. Run `notebooks/01_eda.ipynb` → generates `data/processed/features.csv`
3. Run `notebooks/02_modeling.ipynb` → trains and saves the XGBoost model
