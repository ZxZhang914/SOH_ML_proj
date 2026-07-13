import numpy as np
import pandas as pd
import pytest

from src.features.extract import _ica_peak, compute_soh, extract_cycle_features

FEATURE_KEYS = {
    "v_mean", "v_std", "v_min", "v_max",
    "i_mean", "ica_peak", "cycle_duration_s",
}


def test_compute_soh_relative_to_first_cycle():
    soh = compute_soh({1: 10.0, 2: 9.0, 3: 8.0})
    assert soh[1] == pytest.approx(1.0)
    assert soh[2] == pytest.approx(0.9)
    assert soh[3] == pytest.approx(0.8)


def test_extract_cycle_features_synthetic_discharge():
    n = 100
    df = pd.DataFrame({
        "time":     np.linspace(0.0, 3600.0, n),
        "voltage":  np.linspace(4.2, 2.5, n),
        "current":  np.full(n, -5000.0),
        "capacity": np.linspace(0.0, 5.0, n),
    })
    feats = extract_cycle_features(df)
    assert set(feats) == FEATURE_KEYS
    assert feats["v_max"] == pytest.approx(4.2)
    assert feats["v_min"] == pytest.approx(2.5)
    assert feats["i_mean"] == pytest.approx(5000.0)  # absolute value of current
    assert feats["cycle_duration_s"] == pytest.approx(3600.0)


def test_ica_peak_flat_voltage_returns_nan():
    v = np.full(50, 3.7)
    cap = np.linspace(0.0, 5.0, 50)
    assert np.isnan(_ica_peak(v, cap))
