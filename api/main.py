"""
Battery SOH prediction API.

Serves the trained XGBoost model behind a REST interface:
  GET  /health   — liveness + model status
  POST /predict  — SOH predictions + EOL estimate for a sequence of cycles
  POST /explain  — SHAP values for the same input

Run: uvicorn api.main:app --port 8000
Docs: http://localhost:8000/docs
"""

from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT       = Path(__file__).parent.parent
MODEL_PATH = ROOT / "models" / "xgboost_soh.json"

FEATURE_COLS = [
    "v_mean", "v_std", "v_min", "v_max",
    "i_mean", "ica_peak", "cycle_duration_s",
]
EOL_THRESHOLD = 0.8
MAX_CYCLES    = 20_000  # per-request cap

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        model = xgb.XGBRegressor()
        model.load_model(MODEL_PATH)
        # The checked-in model was trained on CUDA. Always select the CPU in
        # Spaces so inference does not probe for a GPU or retain GPU settings.
        model.set_params(device="cpu", n_jobs=1)
        model.get_booster().set_param({"device": "cpu", "nthread": 1})
        _state["model"]     = model
    yield
    _state.clear()


app = FastAPI(
    title="Battery SOH API",
    description="SOH regression + SHAP explainability for lithium-ion cycle data (HUST dataset features).",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Schemas ───────────────────────────────────────────────────────────────────
class CycleFeatures(BaseModel):
    v_mean:  float = Field(description="Mean discharge voltage (V)", allow_inf_nan=False)
    v_std:   float = Field(description="Voltage standard deviation", allow_inf_nan=False)
    v_min:   float = Field(description="Minimum voltage (V)", allow_inf_nan=False)
    v_max:   float = Field(description="Maximum voltage (V)", allow_inf_nan=False)
    i_mean:  float = Field(description="Mean current (mA)", allow_inf_nan=False)
    ica_peak: float = Field(description="Incremental capacity analysis peak (dQ/dV)", allow_inf_nan=False)
    cycle_duration_s: float = Field(gt=0, description="Cycle duration (s)", allow_inf_nan=False)


class PredictRequest(BaseModel):
    cycles: list[CycleFeatures] = Field(min_length=1, max_length=MAX_CYCLES)


class PredictResponse(BaseModel):
    soh_pred: list[float]
    eol_cycle: int | None = Field(description=f"First cycle index with SOH <= {EOL_THRESHOLD}, if any")
    n_cycles: int


class ExplainResponse(BaseModel):
    shap_values: list[list[float]]
    base_value: float
    feature_names: list[str]


# ── Helpers ───────────────────────────────────────────────────────────────────
def _require_model() -> None:
    if "model" not in _state:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded — train it with notebooks/02_modeling.ipynb first.",
        )


def _to_matrix(cycles: list[CycleFeatures]) -> np.ndarray:
    return np.array(
        [[getattr(c, f) for f in FEATURE_COLS] for c in cycles],
        dtype=np.float32,
    )


def _eol_cycle(soh: np.ndarray) -> int | None:
    """Index of the first cycle at or below the EOL threshold, or None."""
    below = np.nonzero(soh <= EOL_THRESHOLD)[0]
    return int(below[0]) if below.size else None


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "model" in _state}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    _require_model()
    X = _to_matrix(req.cycles)
    soh = _state["model"].predict(X)
    return PredictResponse(
        soh_pred=soh.tolist(), eol_cycle=_eol_cycle(soh), n_cycles=len(soh),
    )


@app.post("/explain", response_model=ExplainResponse)
def explain(req: PredictRequest) -> ExplainResponse:
    _require_model()
    X = _to_matrix(req.cycles)
    # XGBoost computes exact TreeSHAP contributions natively. The last column
    # is the bias term; the preceding columns correspond to FEATURE_COLS.
    contributions = _state["model"].get_booster().predict(
        xgb.DMatrix(X, feature_names=FEATURE_COLS),
        pred_contribs=True,
        iteration_range=(0, _state["model"].best_iteration + 1),
    )
    return ExplainResponse(
        shap_values=contributions[:, :-1].tolist(),
        base_value=float(contributions[0, -1]),
        feature_names=FEATURE_COLS,
    )
