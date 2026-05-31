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

Predicts battery State of Health (SOH) from charge/discharge cycle data using XGBoost and LSTM, with SHAP-based explainability. Deployed as an interactive Streamlit dashboard.

## Project Structure

```
SOH_ML_proj/
├── data/
│   ├── raw/          # Original HUST dataset files
│   └── processed/    # Cleaned features, train/test splits
├── notebooks/        # EDA and experiment notebooks
├── src/
│   ├── features/     # Feature extraction from charge/discharge curves
│   ├── models/       # XGBoost and LSTM training scripts
│   └── visualization/# Plotting utilities
├── models/           # Saved model artifacts
├── app/              # Streamlit dashboard
└── requirements.txt
```

## Dataset

[HUST Battery Dataset](https://data.mendeley.com/datasets/nsc7hnsg4s/2) — 77 lithium-ion cells with varied cycling conditions.

## Roadmap

- [x] Project scaffolding
- [ ] Week 1: Data preprocessing & EDA
- [ ] Week 2: XGBoost baseline + LSTM + SHAP analysis
- [ ] Week 3: Streamlit dashboard
- [ ] Week 4: Deploy to Hugging Face Spaces + README polish

## Quickstart

```bash
pip install -r requirements.txt
streamlit run app/dashboard.py
```
