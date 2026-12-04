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

Predicts lithium-ion battery **State of Health (SOH)** from discharge data (HUST dataset, 77 cells). The project started as an XGBoost + SHAP dashboard. A **leakage audit** then showed that the original full-discharge features let the model recompute the label, so SOH is now also estimated from **partial discharge windows**, with **conformal prediction intervals**.

**Live demo:** [huggingface.co/spaces/warrenzzx/battery-soh-dashboard](https://huggingface.co/spaces/warrenzzx/battery-soh-dashboard): SOH with a 90 % interval from the first 100-400 mAh of a discharge (first tab). The original full-discharge model is kept as a deprecated tab.

---

## Highlights

- **Leakage audit**: a formula with no training (mean current × discharge duration, relative to the first cycle) reaches test MAE **0.0007**, 24× lower than the original XGBoost (**0.0173**). The full-discharge features encode the label.
- **Partial-window SOH**: using only the first **200 mAh (18 % of nominal capacity)** of a discharge from full charge, test MAE **0.0096** (GroupKFold(5): 0.0109 ± 0.0014), better than the original model without using any full-discharge quantity.
- **Uncertainty**: group-aware split conformal intervals cover **93.0 %** of held-out test cycles at 90 % nominal, mean width **0.056 SOH**. Coverage is also checked per cell.
- **Deployed**: `POST /predict_window` takes raw time / current / voltage samples of a partial discharge and returns SOH with a conformal interval. FastAPI service, Streamlit dashboard, 47 pytest tests (including a check that the API reproduces the training pipeline's predictions from raw samples), GitHub Actions CI and a Docker deployment on Hugging Face Spaces.

All numbers come from the scripts in [`experiments/`](experiments/) (fixed seeds). Unless noted, they use the cell-level test split of the original notebook: `GroupShuffleSplit(test_size=0.2, random_state=42)`, 61 train / 16 test cells.

## Leakage audit

The label is `SOH = Q_discharge(cycle) / Q_discharge(first cycle)`. Two of the original features, mean |current| and cycle duration, are computed over the **full** discharge, and `Q = ∫|I|dt ≈ i_mean × duration`. In the HUST protocol the first three discharge stages deliver a fixed charge and the last stage always runs at 2.2 A down to cutoff, so the duration is almost a linear function of capacity (within-cell Pearson r ≥ 0.99998, excluding one cycle with a 10-hour pause).

| Variant | Test MAE | Test RMSE |
|---|---|---|
| Naive formula, no training: `i_mean × duration` / first cycle | **0.0007** | 0.0010 |
| Coulomb counting, trapezoid ∫\|I\|dt / first cycle | 0.0010 | 0.0013 |
| Original XGBoost, all 7 features (retrained) | 0.0173 | 0.0235 |
| XGBoost without `i_mean` and `cycle_duration_s` | 0.0323 | 0.0433 |
| XGBoost with only `i_mean` and `cycle_duration_s` (`colsample_bytree=1.0`) | 0.0141 | 0.0202 |
| Constant predictor (mean training SOH) | 0.0612 | 0.0727 |

The model's accuracy comes from the two leaking features, and SHAP accordingly ranks `cycle_duration_s` and `i_mean` first. The SHAP view in the dashboard therefore explains what the model relies on, not battery physics. Full write-up: [reports/leakage_audit.md](reports/leakage_audit.md).

## Partial-window SOH

A battery management system in a delivery vehicle rarely sees a full discharge. Windows are defined in **charge removed since the last full charge**, and their features use only samples inside the window: voltage shape, per-stage slope and curvature, dV/dQ and incremental capacity (dQ/dV), voltage jumps at current steps and current level. All windows lie within 0-850 mAh; every cycle delivers at least 875 mAh, so no window reaches the cutoff. Voltage-based windows were rejected: on the flat LFP plateau (24 mV over 27 % of capacity), the current level shifts the voltage by up to 99 mV.

The *commissioning fingerprint* adds each feature's change since the cell's first 10 cycles in the same window (a causal running median). A single first cycle is not used as the reference because it is systematically atypical.

Windows starting at full charge (window width = depth of discharge):

| Window | Share of nominal | Test MAE, window only | Test MAE, + fingerprint | GroupKFold(5) MAE, + fingerprint |
|---|---|---|---|---|
| 0-25 mAh | 2 % | 0.0259 | 0.0176 | 0.0182 ± 0.0035 |
| 0-100 mAh | 9 % | 0.0184 | 0.0152 | 0.0144 ± 0.0024 |
| **0-200 mAh** | **18 %** | 0.0160 | **0.0096** | **0.0109 ± 0.0014** |
| 0-400 mAh | 36 % | 0.0157 | 0.0077 | 0.0090 ± 0.0011 |
| 0-600 mAh | 55 % | 0.0110 | 0.0074 | 0.0085 ± 0.0017 |
| 0-850 mAh | 77 % | 0.0080 | 0.0052 | 0.0053 ± 0.0004 |

![MAE vs window width](reports/figures/partial_window_mae_vs_width.png)

Restricted to a window, the naive formula is useless (MAE 0.085-0.089): inside a charge-defined window the delivered charge is fixed by construction. Short windows placed deeper in the discharge, near the end-of-discharge knee, are more accurate, but they need the discharge to reach about 75 % depth and are sensitive to coulomb-counter error. Details, all 48 windows, robustness checks and caveats: [reports/partial_window.md](reports/partial_window.md).

## Uncertainty: conformal intervals

Split conformal regression with calibration cells (16) disjoint from training (45) and test (16) cells, 90 % nominal:

| Model (window from full charge) | Calibration | Test coverage | Mean interval width |
|---|---|---|---|
| 200 mAh + fingerprint | per cycle | **93.0 %** | **0.056** |
| 200 mAh + fingerprint | per cell | 100.0 % | 0.120 |
| 200 mAh, window only | per cycle | 88.5 % | 0.072 |

Average coverage stays close to nominal (0.932 ± 0.035 over 10 calibration-cell draws, 0.897 ± 0.046 with GroupKFold(5)). It does **not** hold for every cell: errors are mostly a per-cell offset, and only 69 % of the 77 cells reach 90 % coverage. Calibrating per cell raises that to 94 % at about twice the width. Details: [reports/conformal.md](reports/conformal.md).

## Model performance summary

Test MAE / RMSE on the 16 held-out test cells:

| Model | Input | Training cells | Test MAE | Test RMSE |
|---|---|---|---|---|
| Original XGBoost (deprecated `/predict`) | 7 features over the full discharge (leaks the label) | 61 | 0.0174 | 0.0238 |
| No-training formula | `i_mean × duration` over the full discharge | none | 0.0007 | 0.0010 |
| XGBoost, partial window | first 200 mAh from full charge | 61 | 0.0160 | 0.0212 |
| XGBoost, partial window + fingerprint | first 200 mAh + first-10-cycle fingerprint | 61 | 0.0096 | 0.0129 |
| **Deployed** (`/predict_window`), window + fingerprint | first 200 mAh + fingerprint | 45 (+16 calibration) | **0.0110** | 0.0146 |

The deployed models are fitted on 45 cells because 16 of the 61 training cells are held out for conformal calibration; that costs some accuracy against the 61-cell model. All six deployed models (100 / 200 / 400 mAh, with and without the fingerprint), 90 % nominal:

| Window from full charge | Fingerprint | Test MAE | Coverage (per cycle) | Width (per cycle) | Coverage (per cell) | Width (per cell) |
|---|---|---|---|---|---|---|
| 0-100 mAh | no | 0.0176 | 93.3 % | 0.098 | 98.2 % | 0.156 |
| 0-100 mAh | yes | 0.0151 | 85.7 % | 0.064 | 97.8 % | 0.114 |
| 0-200 mAh | no | 0.0172 | 88.5 % | 0.072 | 100.0 % | 0.263 |
| **0-200 mAh** | **yes** | **0.0110** | **93.0 %** | **0.056** | 100.0 % | 0.120 |
| 0-400 mAh | no | 0.0175 | 94.5 % | 0.086 | 100.0 % | 0.225 |
| 0-400 mAh | yes | 0.0094 | 95.6 % | 0.053 | 100.0 % | 0.104 |

The LSTM figure reported earlier (MAE 0.0070) has been withdrawn. That model read the same full-discharge features of the previous 10 cycles and was monitored on the test set; it has not been re-evaluated.

## Dashboard and API

- **Partial-window SOH** (`/predict_window`): raw samples from the start of a discharge in, SOH and a 90 % conformal interval out. Window width 100 / 200 / 400 mAh or automatic, optional commissioning fingerprint, per-cycle or per-cell calibration. It warns when the current or the first voltage is outside the training range.
- **Dashboard**: SOH with its interval band against measured SOH for four held-out test cells (2.2-5.5 A), the voltage curve the model sees, and the selected model's test metrics. Upload a JSON file in the request format to use your own data.
- **Deprecated tab and endpoints** (`/predict`, `/explain`): the original full-discharge model with SHAP importance and waterfall plots, kept for comparison. Because of the leakage above, its SHAP view shows what the model relies on, not battery physics.
- Pydantic request validation, auto-generated OpenAPI docs, one-click sample data.

### Architecture

```
┌─────────────────────┐   HTTP    ┌───────────────────────────────┐
│ Streamlit dashboard │ ────────► │ FastAPI model service         │
│ (port 7860, UI)     │           │ (port 8000, internal)         │
└─────────────────────┘           │  window features + 6 XGBoost  │
                                  │  models + conformal intervals │
                                  │  original model + SHAP        │
                                  └───────────────────────────────┘
```

The dashboard is a pure client: feature extraction, inference and SHAP computation happen in the API service. The API computes window features with the same code as the experiments ([`src/features/window.py`](src/features/window.py)). Both processes run in one container (`start.sh`) because HF Spaces exposes a single port; the API stays internal on localhost. Point the dashboard at a remote API with the `SOH_API_URL` env var.

### API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness + status of the original and the partial-window models |
| GET | `/model_info` | Partial-window models: interval half-widths, training current range, test metrics |
| POST | `/predict_window` | SOH + 90 % conformal interval per partial discharge window |
| POST | `/predict` | *Deprecated.* Original model: SOH per cycle + EOL estimate (first cycle with SOH ≤ 0.8) |
| POST | `/explain` | *Deprecated.* SHAP values + base value per cycle for the original model |

`/predict_window` request (one cell per request):

| Field | Meaning |
|---|---|
| `windows` | One object per discharge with `time_s`, `current_ma` (sign ignored) and `voltage_v` lists, sampled from the start of a discharge that follows a full charge. Each must cover at least 100 mAh. |
| `reference_windows` | Optional, up to 10: the same kind of window from the cell's first cycles (commissioning fingerprint). Empty: window-only model. |
| `width_mah` | `100`, `200`, `400` or `"auto"` (widest model that the window and every reference window cover). |
| `calibration` | `"cycle"` (90 % on average over cycles) or `"cell"` (targets 90 % within each cell; 1.6-3.7× wider for the six models). |

Malformed input (unequal lengths, non-increasing time, NaN), windows under 100 mAh or a width longer than the window return 422; missing model files return 503. Interactive docs at `http://localhost:8000/docs` when running locally.

```bash
# last two sample windows of test cell 1-1 (measured SOH 0.759 and 0.750) + its 10 reference windows
python -c "import json; c = json.load(open('app/sample_windows.json'))['cells'][0]; json.dump({'windows': c['windows'][-2:], 'reference_windows': c['reference_windows'], 'width_mah': 200}, open('request.json', 'w'))"
curl -X POST http://localhost:8000/predict_window -H "Content-Type: application/json" -d @request.json
```

```json
{"predictions": [
   {"soh": 0.7405, "lower": 0.7126, "upper": 0.7684, "width_mah": 200, "used_fingerprint": true, "charge_mah": 403.28, "warnings": []},
   {"soh": 0.7474, "lower": 0.7195, "upper": 0.7752, "width_mah": 200, "used_fingerprint": true, "charge_mah": 403.26, "warnings": []}],
 "nominal_coverage": 0.9, "calibration": "cycle", "n_reference_windows": 10, "warnings": []}
```

(values rounded to 4 decimals here)

## Dataset

[HUST Battery Dataset](https://data.mendeley.com/datasets/nsc7hnsg4s/2): 77 LFP/graphite cells, 1,142-2,689 cycles per cell (146,122 cycles). The data show the LFP signature: a 3.6 V charge limit, a flat plateau around 3.1-3.25 V and a ~2 V cutoff. All cells share the same fast-charge protocol; each cell has its own 4-stage constant-current discharge protocol (stage currents 1.1-5.5 A).

## Project Structure

```
SOH_ML_proj/
├── data/
│   ├── raw/              # Raw .pkl files (not tracked)
│   └── processed/        # features.csv and experiment caches (not tracked)
├── notebooks/
│   ├── 01_eda.ipynb      # Data loading, feature extraction, EDA
│   └── 02_modeling.ipynb # Original XGBoost + LSTM training + SHAP
├── experiments/
│   ├── common.py              # Shared split, hyperparameters, metrics
│   ├── leakage_audit.py       # Phase 1: leakage audit
│   ├── partial_window.py      # Phase 2: SOH from partial discharge windows
│   ├── conformal.py           # Phase 3: conformal intervals
│   └── train_window_models.py # Phase 4: trains the deployed partial-window models
├── reports/                   # Generated reports, metric tables and figures
├── src/features/
│   ├── hust_loader.py    # Load .pkl → discharge cycle DataFrames
│   ├── extract.py        # Original full-discharge features + SOH computation
│   └── window.py         # Partial-window features (shared by experiments and API)
├── models/
│   ├── window/           # Deployed partial-window models (6 × XGBoost JSON) + metadata.json
│   ├── xgboost_soh.json  # Original full-discharge XGBoost model (deprecated endpoints)
│   └── scaler.pkl        # StandardScaler for LSTM features
├── api/
│   └── main.py           # FastAPI model service
├── app/
│   ├── dashboard.py          # Streamlit dashboard (API client)
│   ├── sample_windows.json   # Raw partial-discharge samples of 4 test cells (demo + tests)
│   └── sample_data.csv       # 5-cell sample for the deprecated full-discharge view
├── tests/                # pytest suite (API contracts + feature extraction)
├── .github/workflows/
│   └── ci.yml            # CI: pytest + Docker build on every push
├── scripts/
│   └── deploy_hf.sh      # Deploys main to the Hugging Face Space (see Deployment)
├── start.sh              # Launches API + dashboard in one container
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt          # Test-only deps (pytest, httpx)
└── requirements-experiments.txt  # Extra deps for experiments/ (matplotlib, pyarrow)
```

## Quickstart (local)

```bash
conda create -n sohML python=3.11 && conda activate sohML
pip install -r requirements.txt
bash start.sh
```

Then open http://localhost:7860. The partial-window tab loads its sample test cells directly.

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

Covers the `/predict_window` contract (interval width equals the calibrated half-width, automatic width choice, warnings, 422 on malformed or too-short windows, 503 without models), a check that the API reproduces the training pipeline's predictions from raw samples for all six models, the window feature math on synthetic discharges, and the original endpoints (prediction shape, SHAP additivity, input validation). The same suite runs in GitHub Actions on every push, alongside a Docker image build check.

## Deployment

The Space is deployed from `main` with `bash scripts/deploy_hf.sh` (add `--dry-run` to preview). Hugging Face rejects binary files that are not stored with Xet, and the history of `main` contains binary report figures, so `git push hf main` is refused. The script pushes one commit on top of the Space's history whose tree is the tree of `main` without `reports/figures/`, and stops if it would add any other binary file. Models are stored as XGBoost JSON (text) for the same reason.

## Reproducing

1. Download the [HUST dataset](https://data.mendeley.com/datasets/nsc7hnsg4s/2) `.pkl` files into `data/raw/our_data/`.
2. Original model: run `notebooks/01_eda.ipynb` (writes `data/processed/features.csv`), then `notebooks/02_modeling.ipynb`.
3. Experiments (`pip install -r requirements-experiments.txt`):

```bash
python experiments/leakage_audit.py    # ~1 min
python experiments/partial_window.py   # ~25 min; --reuse-sweep regenerates the report in ~3 min
python experiments/conformal.py        # ~2 min, needs the grid cache from partial_window.py
python experiments/train_window_models.py  # ~20 s: models/window/, app/sample_windows.json
```
