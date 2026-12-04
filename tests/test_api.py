import json
import math

import numpy as np
import pytest

from api.main import FEATURE_COLS, _eol_cycle, _state


# ── /health ───────────────────────────────────────────────────────────────────
def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "model_loaded": True, "window_models_loaded": True}


# ── /predict ──────────────────────────────────────────────────────────────────
def test_predict_returns_one_soh_per_cycle(client, cycles):
    resp = client.post("/predict", json={"cycles": cycles})
    assert resp.status_code == 200
    body = resp.json()
    assert body["n_cycles"] == len(cycles)
    assert len(body["soh_pred"]) == len(cycles)
    assert all(math.isfinite(s) and 0.0 < s < 1.5 for s in body["soh_pred"])


def test_full_discharge_endpoints_are_marked_deprecated(client, cycles):
    for path in ("/predict", "/explain"):
        resp = client.post(path, json={"cycles": cycles[:2]})
        assert resp.status_code == 200
        assert resp.headers["Deprecation"] == "true"
    spec = client.get("/openapi.json").json()["paths"]
    assert spec["/predict"]["post"]["deprecated"] is True
    assert spec["/explain"]["post"]["deprecated"] is True
    assert not spec["/predict_window"]["post"].get("deprecated", False)


def test_predict_rejects_missing_field(client, cycles):
    bad = dict(cycles[0])
    del bad["v_mean"]
    resp = client.post("/predict", json={"cycles": [bad]})
    assert resp.status_code == 422


def test_predict_rejects_nonpositive_duration(client, cycles):
    bad = dict(cycles[0], cycle_duration_s=-5)
    resp = client.post("/predict", json={"cycles": [bad]})
    assert resp.status_code == 422


def test_predict_rejects_non_finite_value(client, cycles):
    # httpx refuses to encode NaN; send the (non-standard) JSON token directly
    bad = dict(cycles[0], v_mean=float("nan"))
    resp = client.post("/predict", content=json.dumps({"cycles": [bad]}),
                       headers={"Content-Type": "application/json"})
    assert resp.status_code == 422


def test_predict_rejects_empty_list(client):
    resp = client.post("/predict", json={"cycles": []})
    assert resp.status_code == 422


def test_predict_503_when_model_missing(client, cycles):
    saved = dict(_state)
    _state.clear()
    try:
        resp = client.post("/predict", json={"cycles": cycles[:1]})
        assert resp.status_code == 503
    finally:
        _state.update(saved)


# ── /explain ──────────────────────────────────────────────────────────────────
def test_explain_shape_and_additivity(client, cycles):
    resp = client.post("/explain", json={"cycles": cycles})
    assert resp.status_code == 200
    body = resp.json()
    shap_values = np.array(body["shap_values"])
    assert shap_values.shape == (len(cycles), len(FEATURE_COLS))
    assert body["feature_names"] == FEATURE_COLS
    assert math.isfinite(body["base_value"])

    # SHAP additivity: base_value + sum(shap) == model prediction
    pred = client.post("/predict", json={"cycles": cycles}).json()["soh_pred"]
    reconstructed = body["base_value"] + shap_values.sum(axis=1)
    np.testing.assert_allclose(reconstructed, pred, atol=1e-3)


# ── EOL helper ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "soh, expected",
    [
        ([0.9, 0.85, 0.79, 0.78], 2),   # first crossing
        ([0.8, 0.9], 0),                # threshold is inclusive
        ([0.95, 0.9, 0.85], None),      # never crosses
    ],
)
def test_eol_cycle(soh, expected):
    assert _eol_cycle(np.array(soh)) == expected
