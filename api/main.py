"""
Battery SOH prediction API.

  GET  /health          — liveness + model status
  GET  /model_info      — partial-window models: conformal half-widths, test metrics
  POST /predict_window  — SOH + conformal interval from a partial discharge window
                          (raw time / current / voltage samples)
  POST /predict         — deprecated: original full-discharge model
  POST /explain         — deprecated: SHAP values of the original model

The original model's features (mean current and duration over the full discharge) let it
recompute the label; see the "Leakage audit" section of the README. It is kept so existing
clients keep working.

Run: uvicorn api.main:app --port 8000
Docs: http://localhost:8000/docs
"""

import json
import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

from src.features import window as wf

ROOT       = Path(__file__).parent.parent
MODEL_PATH = ROOT / "models" / "xgboost_soh.json"
WINDOW_DIR = ROOT / "models" / "window"

FEATURE_COLS = [
    "v_mean", "v_std", "v_min", "v_max",
    "i_mean", "ica_peak", "cycle_duration_s",
]
EOL_THRESHOLD = 0.8
MAX_CYCLES    = 20_000  # per-request cap

WINDOW_WIDTHS      = (100, 200, 400)   # mAh from the start of discharge; one model each
MIN_WINDOW_MAH     = WINDOW_WIDTHS[0]
WIDTH_TOLERANCE    = 2.5               # mAh (half a grid step) a window may fall short
MAX_WINDOWS        = 5_000             # per-request cap
MAX_SAMPLES        = 20_000            # per window
MAX_REF_WINDOWS    = 10                # the fingerprint is the median of the first 10 cycles
V_START_SLACK      = 0.01              # V
I_RANGE_SLACK      = 0.02              # relative

_state: dict = {}


def _load_window_models() -> dict | None:
    meta_path = WINDOW_DIR / "metadata.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    models = {}
    for key, m in meta["models"].items():
        booster = xgb.Booster()
        booster.load_model(WINDOW_DIR / m["file"])
        booster.set_param({"device": "cpu", "nthread": 1})
        models[key] = booster
    return {"meta": meta, "models": models}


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
    window = _load_window_models()
    if window is not None:
        _state["window"] = window
    yield
    _state.clear()


app = FastAPI(
    title="Battery SOH API",
    description=(
        "SOH estimation for lithium-ion cells (HUST dataset). `/predict_window` estimates SOH "
        "with a 90 % conformal interval from a partial discharge window. `/predict` and "
        "`/explain` serve the original full-discharge model, whose features leak the label; "
        "they are deprecated."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


def _json_safe(x):
    """Replace NaN / inf (not valid JSON) by strings, recursively."""
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Same as FastAPI's default handler, except that a rejected NaN / inf input echoed back in
    # the error detail no longer turns the 422 into a 500 (JSON cannot encode it).
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(_json_safe(exc.errors()))})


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


FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class DischargeWindow(BaseModel):
    """Samples from the start of one discharge that follows a full charge."""
    time_s: list[FiniteFloat] = Field(
        min_length=2, max_length=MAX_SAMPLES, description="Sample times (s), strictly increasing")
    current_ma: list[FiniteFloat] = Field(
        min_length=2, max_length=MAX_SAMPLES, description="Discharge current (mA); the sign is ignored")
    voltage_v: list[FiniteFloat] = Field(
        min_length=2, max_length=MAX_SAMPLES, description="Terminal voltage (V)")

    @model_validator(mode="after")
    def _consistent(self):
        if not len(self.time_s) == len(self.current_ma) == len(self.voltage_v):
            raise ValueError("time_s, current_ma and voltage_v must have the same length")
        if np.any(np.diff(self.time_s) <= 0):
            raise ValueError("time_s must be strictly increasing")
        return self


class WindowPredictRequest(BaseModel):
    windows: list[DischargeWindow] = Field(
        min_length=1, max_length=MAX_WINDOWS,
        description="One window per discharge, all from the same cell. Each must cover at least "
                    f"{MIN_WINDOW_MAH} mAh of charge from the start of the discharge.")
    reference_windows: list[DischargeWindow] = Field(
        default_factory=list, max_length=MAX_REF_WINDOWS,
        description="The same window from the cell's first cycles (up to 10), for the commissioning "
                    "fingerprint. Leave empty to use the window-only model (wider intervals).")
    width_mah: Literal[100, 200, 400, "auto"] = Field(
        default="auto",
        description="Window width in mAh, or 'auto' for the widest model each window (and every "
                    "reference window) covers.")
    calibration: Literal["cycle", "cell"] = Field(
        default="cycle",
        description="'cycle': 90 % coverage on average over cycles (narrower). 'cell': targets 90 % "
                    "coverage within each cell (wider).")


class WindowPrediction(BaseModel):
    soh: float
    lower: float
    upper: float
    width_mah: int = Field(description="Window width the model used (mAh)")
    used_fingerprint: bool
    charge_mah: float = Field(description="Charge covered by the window's samples (mAh)")
    warnings: list[str]


class WindowPredictResponse(BaseModel):
    predictions: list[WindowPrediction]
    nominal_coverage: float
    calibration: str
    n_reference_windows: int
    warnings: list[str]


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


def _require_window_models() -> dict:
    if "window" not in _state:
        raise HTTPException(
            status_code=503,
            detail="Partial-window models not loaded — run experiments/train_window_models.py first.",
        )
    return _state["window"]


def _resample(windows: list[DischargeWindow]):
    """Raw samples -> stacked (V, I, S, B) grid arrays and the charge each window covers."""
    out = [wf.resample_samples(w.time_s, w.current_ma, w.voltage_v) for w in windows]
    V, I, _, S, B = (np.stack([o[0][k] for o in out]) for k in range(5))
    return (V, I, S, B), np.array([o[1] for o in out])


def _usable_width(charge: float) -> int | None:
    fits = [w for w in WINDOW_WIDTHS if charge + WIDTH_TOLERANCE >= w]
    return fits[-1] if fits else None


def _window_warnings(m: dict, i_mean: float, v_start: float, i_spread: float) -> list[str]:
    rng = m["train_range"]
    lo, hi = rng["i_mean_ma"]
    out = []
    if not lo * (1 - I_RANGE_SLACK) <= i_mean <= hi * (1 + I_RANGE_SLACK):
        out.append(f"Mean current {i_mean:.0f} mA is outside the training range {lo:.0f}-{hi:.0f} mA; "
                   "the prediction is an extrapolation.")
    vlo, vhi = rng["v_start_v"]
    if not vlo - V_START_SLACK <= v_start <= vhi + V_START_SLACK:
        out.append(f"First voltage {v_start:.3f} V is outside the training range {vlo:.3f}-{vhi:.3f} V; "
                   "the window may not start right after a full charge.")
    if i_spread > rng["i_rel_spread_max"] + 0.02:
        out.append(f"Current varies by {i_spread:.0%} within the window; the models were trained on "
                   "constant-current windows.")
    return out


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "model" in _state,
            "window_models_loaded": "window" in _state}


@app.get("/model_info")
def model_info() -> dict:
    """Partial-window models: width, fingerprint use, conformal half-widths, training current
    range and test metrics on the held-out cells (from models/window/metadata.json)."""
    meta = _require_window_models()["meta"]
    keep = ("width_mah", "fingerprint", "q_hat", "train_range", "test")
    return {
        "label": meta["label"],
        "window": meta["window"],
        "nominal_coverage": meta["nominal_coverage"],
        "n_cells": {k: len(v) for k, v in meta["split"].items() if k.endswith("cells")},
        "models": {key: {k: m[k] for k in keep} for key, m in meta["models"].items()},
    }


@app.post("/predict_window", response_model=WindowPredictResponse)
def predict_window(req: WindowPredictRequest) -> WindowPredictResponse:
    """SOH with a split-conformal interval (90 % nominal) from partial discharge windows.

    Each window holds raw samples from the start of a discharge that follows a full charge.
    Only the first `width_mah` of charge is used. With reference windows (the same window from
    the cell's first cycles) the model also uses each feature's change since then.
    """
    state = _require_window_models()
    meta, models = state["meta"], state["models"]

    grids, charges = _resample(req.windows)
    for k, c in enumerate(charges):
        if c + WIDTH_TOLERANCE < MIN_WINDOW_MAH:
            raise HTTPException(422, f"windows[{k}] covers {c:.1f} mAh; at least {MIN_WINDOW_MAH} mAh "
                                     "of charge from the start of discharge is needed.")
    use_ref = len(req.reference_windows) > 0
    max_width = max(WINDOW_WIDTHS)
    if use_ref:
        ref_grids, ref_charges = _resample(req.reference_windows)
        k = int(np.argmin(ref_charges))
        if ref_charges[k] + WIDTH_TOLERANCE < MIN_WINDOW_MAH:
            raise HTTPException(422, f"reference_windows[{k}] covers {ref_charges[k]:.1f} mAh; at least "
                                     f"{MIN_WINDOW_MAH} mAh is needed.")
        max_width = _usable_width(ref_charges[k])

    if req.width_mah == "auto":
        widths = np.array([min(_usable_width(c), max_width) for c in charges])
    else:
        if req.width_mah > max_width:
            raise HTTPException(422, f"width_mah={req.width_mah} but the shortest reference window "
                                     f"covers only {ref_charges.min():.1f} mAh.")
        short = np.flatnonzero(charges + WIDTH_TOLERANCE < req.width_mah)
        if short.size:
            raise HTTPException(422, f"width_mah={req.width_mah} but windows[{short[0]}] covers only "
                                     f"{charges[short[0]]:.1f} mAh.")
        widths = np.full(len(charges), req.width_mah)

    V, I, S, B = grids
    soh = np.empty(len(charges))
    half = np.empty(len(charges))
    notes: list[list[str]] = [[] for _ in charges]
    for width in np.unique(widths):
        rows = np.flatnonzero(widths == width)
        key = f"w{width}_{'ref' if use_ref else 'window'}"
        m = meta["models"][key]
        X = wf.window_features(V[rows], I[rows], S[rows], B[rows], 0.0, float(width))
        Xw = X
        if use_ref:
            R = wf.window_features(*ref_grids, 0.0, float(width))
            X = wf.with_delta(X, wf.fingerprint(R.to_numpy(dtype=float)))
        if list(X.columns) != m["feature_names"]:
            raise RuntimeError(f"Feature mismatch for model {key}")
        soh[rows] = models[key].predict(xgb.DMatrix(X.to_numpy(dtype=float), missing=np.nan))
        half[rows] = m["q_hat"][req.calibration]
        n = int(round(width / wf.Q_STEP)) + 1
        spread = (I[rows, :n].max(1) - I[rows, :n].min(1)) / I[rows, :n].mean(1)
        for r, i_mean, v0, sp in zip(rows, Xw.i_mean, Xw.v_p00, spread):
            notes[r] = _window_warnings(m, float(i_mean), float(v0), float(sp))

    warnings = []
    if use_ref and len(req.reference_windows) < MAX_REF_WINDOWS:
        warnings.append(f"Fingerprint from {len(req.reference_windows)} reference windows; the models "
                        f"were trained with the median of the first {MAX_REF_WINDOWS} cycles.")
    return WindowPredictResponse(
        predictions=[WindowPrediction(soh=float(p), lower=float(p - h), upper=float(p + h),
                                      width_mah=int(w), used_fingerprint=use_ref,
                                      charge_mah=round(float(c), 2), warnings=nt)
                     for p, h, w, c, nt in zip(soh, half, widths, charges, notes)],
        nominal_coverage=meta["nominal_coverage"],
        calibration=req.calibration,
        n_reference_windows=len(req.reference_windows),
        warnings=warnings,
    )


@app.post("/predict", response_model=PredictResponse, deprecated=True)
def predict(req: PredictRequest, response: Response) -> PredictResponse:
    """Deprecated: original full-discharge model. Its features leak the label (see README);
    use /predict_window."""
    response.headers["Deprecation"] = "true"
    _require_model()
    X = _to_matrix(req.cycles)
    soh = _state["model"].predict(X)
    return PredictResponse(
        soh_pred=soh.tolist(), eol_cycle=_eol_cycle(soh), n_cycles=len(soh),
    )


@app.post("/explain", response_model=ExplainResponse, deprecated=True)
def explain(req: PredictRequest, response: Response) -> ExplainResponse:
    """Deprecated: SHAP values of the original model. They show what the model relies on
    (mainly the two features that leak the label), not battery physics."""
    response.headers["Deprecation"] = "true"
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
