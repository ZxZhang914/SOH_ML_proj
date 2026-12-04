"""Unit tests for the partial-window feature code (src/features/window.py), on synthetic data."""

import numpy as np
import pytest

from src.features import window as wf


def synthetic_discharge(q_end=300.0, current_ma=3600.0, v0=3.4, slope_v_per_mah=-0.001, dt=1.0):
    """Constant-current discharge with V linear in charge. At 3600 mA and 1 s steps, every
    sample removes exactly 1 mAh, so samples land on the 5 mAh grid points."""
    t = np.arange(0.0, q_end * 3600.0 / current_ma + dt / 2, dt)
    q = current_ma * t / 3600.0
    return t, np.full_like(t, current_ma), v0 + slope_v_per_mah * q


def features(t, i, v, a=0.0, b=200.0):
    (V, I, _, S, B), charge = wf.resample_samples(t, i, v)
    return wf.window_features(V[None], I[None], S[None], B[None], a, b).iloc[0], charge


def test_charge_axis_constant_current():
    t, i, _ = synthetic_discharge(q_end=100.0)
    q, ends = wf.charge_axis(t, i, np.zeros(len(t), dtype=np.int8))
    np.testing.assert_allclose(q, np.arange(len(t)) * 1.0)
    assert q[-1] == pytest.approx(100.0)
    assert list(ends) == [len(t)]


def test_charge_axis_skips_gap_between_stages():
    # two 50 mAh stages with a 1000 s rest in between: the rest adds no charge
    t = np.r_[np.arange(0, 51.0), 1050.0 + np.arange(0, 51.0)]
    i = np.full(len(t), 3600.0)
    stage = np.r_[np.zeros(51), np.ones(51)].astype(np.int8)
    q, ends = wf.charge_axis(t, i, stage)
    assert q[-1] == pytest.approx(100.0)
    assert list(ends) == [51, 102]


def test_linear_window_features():
    t, i, v = synthetic_discharge()
    f, charge = features(t, i, v, 0.0, 200.0)
    assert charge == pytest.approx(300.0)
    assert f["v_p00"] == pytest.approx(3.4, abs=1e-6)
    assert f["v_p10"] == pytest.approx(3.2, abs=1e-6)
    assert f["v_drop"] == pytest.approx(0.2, abs=1e-6)
    assert f["i_mean"] == pytest.approx(3600.0)
    assert f["n_stages"] == 1
    assert f["s0_slope_mV_per_100mAh"] == pytest.approx(-100.0, rel=1e-4)
    assert f["s0_curv"] == pytest.approx(0.0, abs=1e-2)
    assert f["dvdq_median"] == pytest.approx(-100.0, rel=1e-4)
    # stages 1-2 and current steps are not inside the window
    for col in ("s1_v_mean", "s2_slope_mV_per_100mAh", "step0_dv", "step1_r_mohm"):
        assert np.isnan(f[col])


def test_features_ignore_samples_outside_the_window():
    t, i, v = synthetic_discharge()
    base, _ = features(t, i, v, 0.0, 200.0)
    v2 = v.copy()
    v2[t > 200.0] -= 0.5                     # change everything after 200 mAh
    changed, _ = features(t, i, v2, 0.0, 200.0)
    np.testing.assert_array_equal(base.to_numpy(), changed.to_numpy())


def test_voltage_offset_moves_level_not_shape():
    t, i, v = synthetic_discharge()
    base, _ = features(t, i, v)
    shifted, _ = features(t, i, v - 0.05)
    assert shifted["v_mean"] == pytest.approx(base["v_mean"] - 0.05, abs=1e-6)
    assert shifted["s0_slope_mV_per_100mAh"] == pytest.approx(base["s0_slope_mV_per_100mAh"], abs=1e-3)


def test_current_sign_is_ignored():
    t, i, v = synthetic_discharge()
    pos, _ = features(t, i, v)
    neg, _ = features(t, -i, v)
    np.testing.assert_array_equal(pos.to_numpy(), neg.to_numpy())


def test_fingerprint_and_delta():
    F = np.array([[1.0, np.nan, 3.0], [2.0, np.nan, 5.0], [9.0, np.nan, 4.0]])
    ref = wf.fingerprint(F)
    np.testing.assert_array_equal(ref[[0, 2]], [2.0, 4.0])
    assert np.isnan(ref[1])                  # all-NaN feature stays NaN

    t, i, v = synthetic_discharge()
    (V, I, _, S, B), _ = wf.resample_samples(t, i, v)
    X = wf.window_features(V[None], I[None], S[None], B[None], 0.0, 100.0)
    out = wf.with_delta(X, X.to_numpy(dtype=float)[0])
    assert out.shape[1] == 2 * X.shape[1]
    assert all(c.startswith(wf.DELTA_PREFIX) for c in out.columns[X.shape[1]:])
    assert np.nansum(np.abs(out.iloc[0, X.shape[1]:].to_numpy(dtype=float))) == 0.0
