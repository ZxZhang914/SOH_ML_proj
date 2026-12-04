"""Contract tests for POST /predict_window and GET /model_info.

Uses app/sample_windows.json: raw first-400-mAh samples of README test cells, with the
predictions of the training pipeline (experiments/train_window_models.py)."""

import json
import math

import numpy as np
import pytest

from api.main import MAX_REF_WINDOWS, ROOT, _state

SAMPLE = json.loads((ROOT / "app" / "sample_windows.json").read_text())
META = json.loads((ROOT / "models" / "window" / "metadata.json").read_text())


@pytest.fixture(scope="module")
def cell():
    return SAMPLE["cells"][0]


def truncate(window: dict, charge_mah: float) -> dict:
    """Keep samples up to and including the first one at or beyond `charge_mah`."""
    t, i = np.asarray(window["time_s"]), np.abs(np.asarray(window["current_ma"]))
    q = np.r_[0.0, np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(t))] / 3600.0
    n = int(np.searchsorted(q, charge_mah)) + 1
    return {k: v[:n] for k, v in window.items()}


def post(client, windows, refs=(), **kw):
    return client.post("/predict_window",
                       json={"windows": list(windows), "reference_windows": list(refs), **kw})


@pytest.mark.parametrize("width", [100, 200, 400])
@pytest.mark.parametrize("use_ref", [False, True])
def test_reproduces_training_pipeline(client, width, use_ref):
    """From raw samples, the API must give the training pipeline's predictions."""
    for cell in SAMPLE["cells"]:
        refs = cell["reference_windows"] if use_ref else []
        resp = post(client, cell["windows"], refs, width_mah=width)
        assert resp.status_code == 200
        pred = [p["soh"] for p in resp.json()["predictions"]]
        expected = cell["expected"][f"w{width}_{'ref' if use_ref else 'window'}"]
        np.testing.assert_allclose(pred, expected, atol=1e-6)


def test_response_contract(client, cell):
    resp = post(client, cell["windows"][:5], cell["reference_windows"], width_mah=200)
    assert resp.status_code == 200
    body = resp.json()
    assert body["nominal_coverage"] == pytest.approx(0.9)
    assert body["calibration"] == "cycle"
    assert body["n_reference_windows"] == len(cell["reference_windows"])
    assert body["warnings"] == []
    q = META["models"]["w200_ref"]["q_hat"]["cycle"]
    assert len(body["predictions"]) == 5
    for p in body["predictions"]:
        assert math.isfinite(p["soh"]) and 0.5 < p["soh"] < 1.2
        assert p["lower"] < p["soh"] < p["upper"]
        assert p["upper"] - p["lower"] == pytest.approx(2 * q)
        assert p["width_mah"] == 200
        assert p["used_fingerprint"] is True
        assert p["charge_mah"] >= 400
        assert p["warnings"] == []


def test_cell_level_calibration_is_wider(client, cell):
    def width(calibration):
        p = post(client, cell["windows"][:1], calibration=calibration, width_mah=200).json()["predictions"][0]
        return p["upper"] - p["lower"]
    assert width("cell") > width("cycle")


def test_auto_width_uses_widest_covered_model(client, cell):
    windows = [truncate(cell["windows"][0], 250), cell["windows"][1]]
    preds = post(client, windows).json()["predictions"]
    assert [p["width_mah"] for p in preds] == [200, 400]
    assert all(not p["used_fingerprint"] for p in preds)
    # with the fingerprint, every reference window must cover the width as well
    refs = [truncate(w, 150) for w in cell["reference_windows"]]
    preds = post(client, windows, refs).json()["predictions"]
    assert [p["width_mah"] for p in preds] == [100, 100]


def test_few_reference_windows_warns(client, cell):
    body = post(client, cell["windows"][:1], cell["reference_windows"][:3]).json()
    assert body["n_reference_windows"] == 3
    assert any("3 reference windows" in w for w in body["warnings"])


def test_out_of_range_inputs_warn(client, cell):
    w = cell["windows"][0]
    low_current = dict(w, current_ma=[c * 0.15 for c in w["current_ma"]],
                       time_s=[t / 0.15 for t in w["time_s"]])       # same charge, 0.8 A
    low_voltage = dict(w, voltage_v=[v - 0.3 for v in w["voltage_v"]])
    preds = post(client, [low_current, low_voltage], width_mah=200).json()["predictions"]
    assert any("outside the training range" in m and "mA" in m for m in preds[0]["warnings"])
    assert any("First voltage" in m for m in preds[1]["warnings"])


@pytest.mark.parametrize("bad", [
    {"width_mah": 150},
    {"calibration": "global"},
])
def test_rejects_invalid_options(client, cell, bad):
    assert post(client, cell["windows"][:1], **bad).status_code == 422


def test_rejects_window_shorter_than_100_mah(client, cell):
    resp = post(client, [cell["windows"][0], truncate(cell["windows"][1], 60)])
    assert resp.status_code == 422
    assert "windows[1]" in resp.json()["detail"]


def test_rejects_width_longer_than_window(client, cell):
    resp = post(client, [truncate(cell["windows"][0], 250)], width_mah=400)
    assert resp.status_code == 422


def test_rejects_short_reference_window(client, cell):
    refs = list(cell["reference_windows"])
    refs[2] = truncate(refs[2], 50)
    resp = post(client, cell["windows"][:1], refs)
    assert resp.status_code == 422
    assert "reference_windows[2]" in resp.json()["detail"]


@pytest.mark.parametrize("mutate", [
    lambda w: dict(w, voltage_v=w["voltage_v"][:-1]),                  # length mismatch
    lambda w: dict(w, time_s=[w["time_s"][0]] + w["time_s"][:-1]),     # not strictly increasing
    lambda w: {k: v for k, v in w.items() if k != "current_ma"},        # missing field
    lambda w: dict(w, time_s=w["time_s"][:1], current_ma=w["current_ma"][:1],
                   voltage_v=w["voltage_v"][:1]),                       # a single sample
])
def test_rejects_malformed_window(client, cell, mutate):
    assert post(client, [mutate(cell["windows"][0])]).status_code == 422


def test_rejects_non_finite_samples(client, cell):
    w = dict(cell["windows"][0])
    w["voltage_v"] = [float("nan")] + w["voltage_v"][1:]
    # httpx refuses to encode NaN; send the (non-standard) JSON token directly
    resp = client.post("/predict_window", content=json.dumps({"windows": [w]}),
                       headers={"Content-Type": "application/json"})
    assert resp.status_code == 422
    assert resp.json()["detail"][0]["loc"][-2:] == ["voltage_v", 0]


def test_rejects_too_many_reference_windows(client, cell):
    refs = cell["reference_windows"] + cell["reference_windows"][:1]
    assert len(refs) == MAX_REF_WINDOWS + 1
    assert post(client, cell["windows"][:1], refs).status_code == 422


def test_rejects_empty_request(client):
    assert post(client, []).status_code == 422


def test_503_when_window_models_missing(client, cell):
    saved = _state.pop("window")
    try:
        assert post(client, cell["windows"][:1]).status_code == 503
        assert client.get("/model_info").status_code == 503
        assert client.get("/health").json()["window_models_loaded"] is False
    finally:
        _state["window"] = saved


def test_model_info(client):
    body = client.get("/model_info").json()
    assert body["nominal_coverage"] == pytest.approx(0.9)
    assert set(body["models"]) == {f"w{w}_{t}" for w in (100, 200, 400) for t in ("window", "ref")}
    m = body["models"]["w200_ref"]
    assert m["width_mah"] == 200 and m["fingerprint"] is True
    assert m["q_hat"]["cell"] > m["q_hat"]["cycle"] > 0
    assert body["n_cells"] == {"fit_cells": 45, "calibration_cells": 16, "test_cells": 16}
