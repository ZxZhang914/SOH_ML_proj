"""
Partial-window discharge features (shared by experiments/ and the API).

A window is a span of *charge removed since the start of a discharge* (mAh), [a, b].
Each discharge is resampled onto a common charge grid (Q_GRID, 5 mAh steps) and the
features of a window use only grid points inside it: voltage shape, per-stage level,
slope and curvature, dV/dQ and incremental capacity (dQ/dV), voltage jumps at current
steps, and the current level. Nothing depends on the full-cycle duration or charge.

Conventions
  * current is a magnitude in mA (the sign is dropped)
  * `stage` numbers the constant-current segments of the discharge (0, 1, 2, ...)
  * q is a per-stage trapezoid of |I| dt in mAh, carried across stage boundaries
    without integrating over gaps between stages (no current flows there)

The commissioning fingerprint is the median of the same window's features over a cell's
first (up to 10) cycles; the model input then also contains each feature's change since
the fingerprint (columns prefixed with "d_").
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

Q_STEP = 5.0                                    # grid resolution in mAh
Q_MAX = 850.0                                   # longest window used in the experiments
Q_GRID = np.arange(0.0, Q_MAX + Q_STEP / 2, Q_STEP)
N_BOUNDARIES = 3                                # current steps between the 4 HUST stages
REF_CYCLES = 10                                 # cycles in the commissioning fingerprint
DELTA_PREFIX = "d_"


# ─────────────────────────────────────────────────────────────────────────────
# Raw samples -> common charge grid
# ─────────────────────────────────────────────────────────────────────────────

def charge_axis(t: np.ndarray, i: np.ndarray, stage: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Charge removed since the first sample (mAh), and the end index of every stage.

    `t` in s, `i` in mA (magnitude); `stage` is constant within a segment."""
    change = np.flatnonzero(stage[1:] != stage[:-1]) + 1
    starts, ends = np.r_[0, change], np.r_[change, len(stage)]
    q = np.empty(len(t))
    acc = 0.0
    for s, e in zip(starts, ends):
        seg = np.r_[0.0, np.cumsum(0.5 * (i[s + 1:e] + i[s:e - 1]) * np.diff(t[s:e]))] / 3600.0
        q[s:e] = acc + seg
        acc = q[e - 1]
    return q, ends


def resample(t, i, v, q, stage, ends):
    """One discharge on Q_GRID: (V, I, T, S, B) as float32 / int8 arrays.

    V, I, T: voltage, current and time since the first sample, interpolated at the grid
    charges (values beyond the last sample are held constant, so only grid points up to
    q[-1] are meaningful). S: stage of the last sample at or before each grid point.
    B: per stage boundary [q, v_before, v_after, i_before, i_after], NaN if absent."""
    j = np.clip(np.searchsorted(q, Q_GRID, side="right") - 1, 0, len(q) - 1)
    b = np.full((N_BOUNDARIES, 5), np.nan)
    for k in range(min(N_BOUNDARIES, len(ends) - 1)):
        e = ends[k]
        b[k] = [q[e - 1], v[e - 1], v[e], i[e - 1], i[e]]
    return (np.interp(Q_GRID, q, v).astype(np.float32), np.interp(Q_GRID, q, i).astype(np.float32),
            np.interp(Q_GRID, q, t - t[0]).astype(np.float32), stage[j].astype(np.int8),
            b.astype(np.float32))


def resample_samples(t, i, v, stage=None):
    """Raw samples of one discharge (from its start) -> (V, I, T, S, B) and the charge covered.

    Without `stage`, all samples are treated as one constant-current stage."""
    t = np.asarray(t, dtype=float)
    i = np.abs(np.asarray(i, dtype=float))
    v = np.asarray(v, dtype=float)
    stage = np.zeros(len(t), dtype=np.int8) if stage is None else np.asarray(stage, dtype=np.int8)
    q, ends = charge_axis(t, i, stage)
    return resample(t, i, v, q, stage, ends), float(q[-1])


# ─────────────────────────────────────────────────────────────────────────────
# Window features (vectorised over discharges)
# ─────────────────────────────────────────────────────────────────────────────

def window_features(V, I, S, B, a: float, b: float) -> pd.DataFrame:
    """Features of the window [a, b] mAh, one row per discharge.

    V, I, S: (n, len(Q_GRID)) arrays from `resample`; B: (n, N_BOUNDARIES, 5)."""
    ia, ib = int(round(a / Q_STEP)), int(round(b / Q_STEP))
    V = V[:, ia:ib + 1].astype(float)
    I = I[:, ia:ib + 1].astype(float)
    S = S[:, ia:ib + 1]
    q = Q_GRID[ia:ib + 1]
    n = V.shape[1]
    f: dict[str, np.ndarray] = {}

    # Shape of the voltage curve: 11 points evenly spaced over the window
    for j, c in enumerate(np.round(np.linspace(0, n - 1, 11)).astype(int)):
        f[f"v_p{j:02d}"] = V[:, c]
    f["v_mean"] = V.mean(1)
    f["v_std"] = V.std(1)
    f["v_drop"] = V[:, 0] - V[:, -1]
    f["i_mean"] = I.mean(1)
    f["n_stages"] = (np.diff(S, axis=1) != 0).sum(1) + 1.0

    # Per constant-current stage inside the window: level, slope and curvature of V(q)
    x = (q - q.mean()) / 100.0                       # units of 100 mAh
    for k in range(3):
        m = (S == k).astype(float)
        cnt = m.sum(1)
        s = [(m * x ** p).sum(1) for p in range(5)]
        tv = [(m * V * x ** p).sum(1) for p in range(3)]
        with np.errstate(invalid="ignore", divide="ignore"):
            slope = (s[0] * tv[1] - s[1] * tv[0]) / (s[0] * s[2] - s[1] ** 2)
            A = np.stack([np.stack([s[0], s[1], s[2]], -1), np.stack([s[1], s[2], s[3]], -1),
                          np.stack([s[2], s[3], s[4]], -1)], -2)
            rhs = np.stack(tv, -1)
            ok = cnt >= 4
            curv = np.full(len(V), np.nan)
            if ok.any():
                curv[ok] = np.linalg.solve(A[ok], rhs[ok][..., None])[:, 2, 0]
            f[f"s{k}_v_mean"] = np.where(cnt >= 1, tv[0] / cnt, np.nan)
            f[f"s{k}_i"] = np.where(cnt >= 1, (m * I).sum(1) / cnt, np.nan)
        f[f"s{k}_slope_mV_per_100mAh"] = np.where(cnt >= 3, slope * 1000, np.nan)
        f[f"s{k}_curv"] = curv * 1000

    # dV/dQ over 15 mAh spans within one stage, and the incremental capacity dQ/dV (ICA)
    span = min(3, n - 1)
    dvdq = (V[:, span:] - V[:, :-span]) / (span * Q_STEP) * 1e5        # mV per 100 mAh
    valid = S[:, span:] == S[:, :-span]
    dvdq = np.where(valid, dvdq, np.nan)
    with np.errstate(all="ignore"):
        f["dvdq_min"] = np.nanmin(dvdq, 1)
        f["dvdq_median"] = np.nanmedian(dvdq, 1)
        last_valid = np.where(valid.any(1), valid.shape[1] - 1 - np.argmax(valid[:, ::-1], 1), 0)
        f["dvdq_end"] = np.where(valid.any(1), dvdq[np.arange(len(V)), last_valid], np.nan)
        ica = np.where(valid, 1e5 / np.maximum(np.abs(dvdq), 0.1), -np.inf)   # mAh per V
        arg = np.argmax(ica, 1)
        has = valid.any(1)
        f["ica_peak_mAh_per_V"] = np.where(has, ica[np.arange(len(V)), arg], np.nan)
        vmid = 0.5 * (V[:, span:] + V[:, :-span])
        f["ica_peak_v"] = np.where(has, vmid[np.arange(len(V)), arg], np.nan)
        f["ica_peak_pos"] = np.where(has, arg / max(dvdq.shape[1] - 1, 1), np.nan)

    # Current steps (stage boundaries) strictly inside the window: voltage jump and IR
    for k in range(2):
        qb, vb, va, ib_, ia_ = (B[:, k, c].astype(float) for c in range(5))
        inside = (qb > a + Q_STEP) & (qb < b - Q_STEP)
        dv, di = va - vb, ib_ - ia_                     # di > 0 when the current drops
        f[f"step{k}_dv"] = np.where(inside, dv, np.nan)
        f[f"step{k}_di"] = np.where(inside, di, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            f[f"step{k}_r_mohm"] = np.where(inside & (np.abs(di) >= 500), dv / di * 1e6, np.nan)
    return pd.DataFrame(f)


# ─────────────────────────────────────────────────────────────────────────────
# Commissioning fingerprint
# ─────────────────────────────────────────────────────────────────────────────

def fingerprint(F_ref: np.ndarray) -> np.ndarray:
    """Feature-wise median over reference discharges (rows), ignoring NaN.

    Features that are NaN in every reference row (e.g. a stage absent from the window)
    stay NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(F_ref, axis=0)


def with_delta(X: pd.DataFrame, ref: np.ndarray) -> pd.DataFrame:
    """X plus its change since `ref` (one fingerprint row per row of X, or one for all)."""
    F = X.to_numpy(dtype=float)
    delta = pd.DataFrame(F - ref, columns=[f"{DELTA_PREFIX}{c}" for c in X.columns])
    return pd.concat([X.reset_index(drop=True), delta], axis=1)
