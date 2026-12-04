"""
Phase 2 - SOH from partial discharge windows.

Setting: a BMS only sees part of a discharge. A window is defined in *charge removed since
the last full charge* (mAh), [q_start, q_start + width], with q_start + width <= 850 mAh.
Every HUST cycle delivers at least 880 mAh, so every cycle contains every window in full,
the cutoff voltage is never inside a window, and window availability carries no
information about health. Features use only samples inside the window (V, I, and the
coulomb count *within* the window); nothing depends on full-cycle duration or charge, and
the instrument's absolute `Capacity (mAh)` column is never used (its value at the start of
a discharge is the previous charge capacity, i.e. close to the label).

Per window we train XGBoost (notebook hyperparameters) on two feature sets:
  * "window":        features of the current cycle's window only
  * "window + ref":  the same plus their change since the cell's commissioning fingerprint
                     (causal running median of the same window over its first 10 cycles)
and compare against the Phase 1 naive estimator restricted to the window.

Position selection is done honestly: for each width, the start position is chosen by
GroupKFold(5) on the 61 training cells only, then evaluated on the README test cells.

Usage (from the repo root):
    python experiments/partial_window.py                 # reuse the cached grid
    python experiments/partial_window.py --rebuild-cache
    python experiments/partial_window.py --reuse-sweep   # report/figures from the saved sweep CSV

Outputs:
    data/processed/partial_window_grid.npz      (cache, git-ignored)
    reports/partial_window.md
    reports/partial_window_metrics.csv
    reports/partial_window_shift.csv
    reports/figures/discharge_curves.png
    reports/figures/partial_window_mae_vs_width.png
    reports/figures/partial_window_heatmap.png
"""

from __future__ import annotations

import argparse
import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402

from common import (FIGURES_DIR, PROCESSED_DIR, RAW_DIR, REPORTS_DIR, ROOT, SEED,  # noqa: E402
                    XGB_PARAMS, cell_split, df_to_markdown, group_kfold,
                    list_cell_files, metrics)

CACHE_PATH = PROCESSED_DIR / "partial_window_grid.npz"
NOMINAL_MAH = 1100.0
Q_STEP = 5.0                       # grid resolution in mAh
Q_MAX = 850.0                      # windows never extend past this (min capacity is 880 mAh)
Q_GRID = np.arange(0.0, Q_MAX + Q_STEP / 2, Q_STEP)
N_BOUNDARIES = 3                   # discharge_0|1, 1|2, 2|3
WIDTHS = [25, 50, 100, 200, 300, 400, 600, 850]
START_STEP = 100                   # window starts every 100 mAh (48 windows)
INNER_SUBSAMPLE = 4                # every 4th cycle for the inner (selection) CV only
MAE_TARGETS = [0.02, 0.015, 0.01, 0.0075]
REF_CYCLES = 10                    # commissioning fingerprint: first 10 cycles of each cell

# Palette (dataviz reference instance): categorical slots 1-3 and the blue sequential ramp
C_TEXT, C_MUTED, C_GRID = "#191919", "#666666", "#d9d9d9"
C_SERIES = ["#257de0", "#f47230", "#00b894"]
BLUES = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Raw data -> per-cycle discharge curves on a common charge grid
# ─────────────────────────────────────────────────────────────────────────────

def discharge_curve(df: pd.DataFrame):
    """Discharge samples with q = charge removed since the start of discharge (mAh).

    q is a per-stage trapezoid of |I| dt, carried across stage boundaries without
    integrating over the unrecorded inter-stage gaps (no current flows there)."""
    d = df[df["Status"].str.contains("discharge", case=False, na=False)]
    t = d["Time (s)"].to_numpy(dtype=float)
    i = np.abs(d["Current (mA)"].to_numpy(dtype=float))
    v = d["Voltage (V)"].to_numpy(dtype=float)
    status = d["Status"].to_numpy()
    change = np.flatnonzero(status[1:] != status[:-1]) + 1
    starts, ends = np.r_[0, change], np.r_[change, len(status)]
    q = np.empty(len(t))
    stage = np.empty(len(t), dtype=np.int8)
    acc = 0.0
    for k, (s, e) in enumerate(zip(starts, ends)):
        seg = np.r_[0.0, np.cumsum(0.5 * (i[s + 1:e] + i[s:e - 1]) * np.diff(t[s:e]))] / 3600.0
        q[s:e] = acc + seg
        acc = q[e - 1]
        stage[s:e] = k
    return t, i, v, q, stage, ends


def _process_cell(path: str):
    with open(path, "rb") as f:
        raw = pickle.load(f)
    cell = raw[next(iter(raw))]
    cell_id = Path(path).stem
    dq = cell["dq"]
    first = min(dq.keys())
    meta, V, I, T, S, B, CH = [], [], [], [], [], [], []
    for cyc in sorted(cell["data"].keys()):
        df = cell["data"][cyc]
        t, i, v, q, stage, ends = discharge_curve(df)
        if len(t) == 0:
            continue
        # last sample with q <= grid point decides the stage of that grid point
        j = np.clip(np.searchsorted(q, Q_GRID, side="right") - 1, 0, len(q) - 1)
        V.append(np.interp(Q_GRID, q, v))
        I.append(np.interp(Q_GRID, q, i))
        T.append(np.interp(Q_GRID, q, t - t[0]))
        S.append(stage[j])
        b = np.full((N_BOUNDARIES, 5), np.nan)   # q_b, v_before, v_after, i_before, i_after
        for k in range(min(N_BOUNDARIES, len(ends) - 1)):
            e = ends[k]
            b[k] = [q[e - 1], v[e - 1], v[e], i[e - 1], i[e]]
        B.append(b)
        ch = df[~df["Status"].str.contains("discharge", case=False, na=False)]
        CH.append([ch["Voltage (V)"].max(), ch["Current (mA)"].iloc[0] if len(ch) else np.nan])
        meta.append({"cell_id": cell_id, "cycle": cyc, "dq": dq[cyc], "soh": dq[cyc] / dq[first],
                     "first_dq_cycle": first, "q_total": q[-1], "v_first": v[0], "v_last": v[-1],
                     "v_max_dis": v.max(), "v_min_dis": v.min()})
    return (pd.DataFrame(meta), np.array(V, np.float32), np.array(I, np.float32),
            np.array(T, np.float32), np.array(S, np.int8), np.array(B, np.float32),
            np.array(CH, np.float32))


class Grid:
    """All cycles on the common charge grid (row order = features.csv order)."""

    def __init__(self, meta, V, I, T, S, B, CH):
        self.meta, self.V, self.I, self.T, self.S, self.B, self.CH = meta, V, I, T, S, B, CH
        first = (meta.cycle == meta.first_dq_cycle).to_numpy()
        row_of_first = pd.Series(np.flatnonzero(first), index=meta.cell_id[first].to_numpy())
        self.first_row = meta.cell_id.map(row_of_first).to_numpy()

    @classmethod
    def build(cls, raw_dir: Path, workers: int) -> "Grid":
        files = [str(p) for p in list_cell_files(raw_dir)]
        print(f"Reading {len(files)} raw cell files with {workers} workers ...")
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_process_cell, files))
        meta = pd.concat([p[0] for p in parts], ignore_index=True)
        arrays = [np.concatenate([p[k] for p in parts]) for k in range(1, 7)]
        print(f"  {len(meta):,} cycles in {time.time() - t0:.0f}s")
        return cls(meta, *arrays)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, V=self.V, I=self.I, T=self.T, S=self.S, B=self.B, CH=self.CH,
                 **{f"meta_{c}": self.meta[c].to_numpy() for c in self.meta.columns})

    @classmethod
    def load(cls, path: Path) -> "Grid":
        z = np.load(path, allow_pickle=True)
        meta = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
        return cls(meta, z["V"], z["I"], z["T"], z["S"], z["B"], z["CH"])


# ─────────────────────────────────────────────────────────────────────────────
# 2. Window features (vectorised over all cycles)
# ─────────────────────────────────────────────────────────────────────────────

def window_features(g: Grid, a: float, b: float) -> pd.DataFrame:
    """Features of the window [a, b] mAh using only grid points inside it."""
    ia, ib = int(round(a / Q_STEP)), int(round(b / Q_STEP))
    V = g.V[:, ia:ib + 1].astype(float)
    I = g.I[:, ia:ib + 1].astype(float)
    S = g.S[:, ia:ib + 1]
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
        qb, vb, va, ib_, ia_ = (g.B[:, k, c].astype(float) for c in range(5))
        inside = (qb > a + Q_STEP) & (qb < b - Q_STEP)
        dv, di = va - vb, ib_ - ia_                     # di > 0 when the current drops
        f[f"step{k}_dv"] = np.where(inside, dv, np.nan)
        f[f"step{k}_di"] = np.where(inside, di, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            f[f"step{k}_r_mohm"] = np.where(inside & (np.abs(di) >= 500), dv / di * 1e6, np.nan)
    return pd.DataFrame(f)


def add_reference(g: Grid, X: pd.DataFrame, n_ref: int = REF_CYCLES,
                  ref_from: pd.DataFrame | None = None) -> pd.DataFrame:
    """Append the change of every feature since the cell's commissioning fingerprint.

    The fingerprint is the median of the same window's features over the cell's first
    `n_ref` cycles, computed causally: cycle number p (0-based within the cell) uses the
    median over cycles 0..min(p, n_ref - 1), so nothing from later cycles is used. A single
    first cycle is a poor reference here: its voltages are systematically offset from the
    following cycles (see report). `ref_from` takes the fingerprint from other features of the
    same rows (used to displace the current window but not the fingerprint)."""
    F = X.to_numpy(dtype=float)
    R = F if ref_from is None else ref_from.to_numpy(dtype=float)
    pos = g.meta.groupby("cell_id", sort=False).cumcount().to_numpy()
    ref = np.empty_like(F)
    for cid, rows in g.meta.groupby("cell_id", sort=False).indices.items():
        rows = rows[np.argsort(pos[rows])]
        head = R[rows[:n_ref]]
        with warnings.catch_warnings():          # all-NaN columns (stage absent from window)
            warnings.simplefilter("ignore", RuntimeWarning)
            expanding = np.stack([np.nanmedian(head[:k + 1], axis=0) for k in range(len(head))])
        ref[rows] = expanding[np.minimum(pos[rows], len(head) - 1)]
    delta = pd.DataFrame(F - ref, columns=[f"d_{c}" for c in X.columns])
    return pd.concat([X.reset_index(drop=True), delta], axis=1)


def naive_in_window(g: Grid, a: float, b: float) -> np.ndarray:
    """Phase 1 naive estimator restricted to the window: i_mean x duration / first cycle."""
    ia, ib = int(round(a / Q_STEP)), int(round(b / Q_STEP))
    qn = g.I[:, ia:ib + 1].astype(float).mean(1) * (g.T[:, ib] - g.T[:, ia]).astype(float)
    return qn / qn[g.first_row]


# ─────────────────────────────────────────────────────────────────────────────
# 3. Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def _fit_predict(X, y, tr, te):
    model = xgb.XGBRegressor(**XGB_PARAMS)
    model.fit(X[tr], y[tr])
    return model.predict(X[te])


def evaluate_config(X: np.ndarray, y, groups, split, folds, inner_folds) -> dict:
    train_idx, test_idx = split
    pred = _fit_predict(X, y, train_idx, test_idx)
    out = {f"test_{k}": v for k, v in metrics(y[test_idx], pred).items()}
    oof = np.full(len(y), np.nan)
    fold_m = []
    for tr, te in folds:
        oof[te] = _fit_predict(X, y, tr, te)
        fold_m.append(metrics(y[te], oof[te]))
    cell_mae = pd.Series(np.abs(oof - y)).groupby(groups).mean()
    out.update({
        "gkf_mae_mean": np.mean([m["mae"] for m in fold_m]),
        "gkf_mae_std": np.std([m["mae"] for m in fold_m], ddof=1),
        "gkf_rmse_mean": np.mean([m["rmse"] for m in fold_m]),
        "gkf_rmse_std": np.std([m["rmse"] for m in fold_m], ddof=1),
        "cell_mae_mean": cell_mae.mean(), "cell_mae_std": cell_mae.std(ddof=1),
        "inner_cv_mae": np.mean([mean_abs(y[te], _fit_predict(X, y, tr, te)) for tr, te in inner_folds]),
    })
    return out


def mean_abs(a, b):
    return float(np.mean(np.abs(a - b)))


def make_inner_folds(groups, train_idx, cycles):
    """GroupKFold(5) over the training cells only, on every INNER_SUBSAMPLE-th cycle."""
    sub = train_idx[(cycles[train_idx] % INNER_SUBSAMPLE) == 0]
    return [(sub[tr], sub[te]) for tr, te in group_kfold(groups[sub], 5)]


def run_sweep(g: Grid) -> pd.DataFrame:
    y = g.meta.soh.to_numpy()
    groups = g.meta.cell_id.to_numpy()
    cycles = g.meta.cycle.to_numpy()
    split = cell_split(groups)
    folds = group_kfold(groups, 5)
    inner = make_inner_folds(groups, split[0], cycles)

    configs = [(w, s) for w in WIDTHS for s in np.arange(0, Q_MAX - w + 1e-9, START_STEP)]
    print(f"Sweeping {len(configs)} windows x 2 feature sets ...")
    rows = []
    t_start = time.time()
    for n_done, (w, s) in enumerate(configs, 1):
        a, b = float(s), float(s + w)
        Xw = window_features(g, a, b)
        naive = naive_in_window(g, a, b)
        te = split[1]
        naive_m = metrics(y[te], naive[te])
        naive_fold = [mean_abs(y[f_te], naive[f_te]) for _, f_te in folds]
        for name, X in [("window", Xw), ("window + ref", add_reference(g, Xw))]:
            r = evaluate_config(X.to_numpy(dtype=float), y, groups, split, folds, inner)
            r.update({"features": name, "width": w, "start": s, "end": s + w, "n_features": X.shape[1],
                      "naive_test_mae": naive_m["mae"], "naive_test_rmse": naive_m["rmse"],
                      "naive_gkf_mae_mean": np.mean(naive_fold),
                      "naive_ratio_test_mean": float(naive[te].mean()),
                      "naive_ratio_test_std": float(naive[te].std())})
            rows.append(r)
        last = rows[-2:]
        print(f"  [{n_done:3d}/{len(configs)}] W={w:4d} start={s:4.0f}: test MAE window "
              f"{last[0]['test_mae']:.4f} | +ref {last[1]['test_mae']:.4f} | naive "
              f"{naive_m['mae']:.4f}  ({time.time() - t_start:.0f}s)", flush=True)
    return pd.DataFrame(rows)


def select_positions(res: pd.DataFrame) -> pd.DataFrame:
    """Per (feature set, width): start chosen by inner CV on training cells."""
    idx = res.groupby(["features", "width"]).inner_cv_mae.idxmin()
    return res.loc[idx].sort_values(["features", "width"]).reset_index(drop=True)


def anchor_shift(g: Grid, sel: pd.DataFrame, shifts=(-20, -10, 10, 20)) -> pd.DataFrame:
    """Coulomb-counter error: train at the true window, test on windows displaced by `shift` mAh.

    Only windows that start after the discharge onset need a counter to be located. With the
    fingerprint, the fingerprint is taken at the true position and only the current window is
    displaced (worst case)."""
    y = g.meta.soh.to_numpy()
    tr, te = cell_split(g.meta.cell_id.to_numpy())
    rows = []
    for r in sel[sel.start > 0].itertuples():
        a, b = float(r.start), float(r.end)
        X_true = window_features(g, a, b)
        use_ref = r.features == "window + ref"
        X_fit = (add_reference(g, X_true) if use_ref else X_true).to_numpy(dtype=float)
        model = xgb.XGBRegressor(**XGB_PARAMS).fit(X_fit[tr], y[tr])
        row = {"features": r.features, "width": int(r.width), "start": int(r.start),
               "shift_0": mean_abs(y[te], model.predict(X_fit[te]))}
        for d in shifts:
            if a + d < 0 or b + d > Q_MAX:
                row[f"shift_{d:+d}"] = np.nan
                continue
            X_s = window_features(g, a + d, b + d)
            X_eval = add_reference(g, X_s, ref_from=X_true) if use_ref else X_s
            row[f"shift_{d:+d}"] = mean_abs(y[te], model.predict(X_eval.to_numpy(dtype=float)[te]))
        rows.append(row)
        print(f"  shift {r.features:12s} W={int(r.width):4d} start={int(r.start):4d}: " +
              " ".join(f"{k[6:]}={v:.4f}" for k, v in row.items() if k.startswith("shift_") and np.isfinite(v)))
    return pd.DataFrame(rows)


def position_agnostic(g: Grid, widths=(100, 200, 400)) -> pd.DataFrame:
    """One model per width, trained on windows from all start positions pooled, with no
    information about where the window sits (the BMS does not know q_start)."""
    y_all = g.meta.soh.to_numpy()
    groups = g.meta.cell_id.to_numpy()
    cycles = g.meta.cycle.to_numpy()
    train_idx, test_idx = cell_split(groups)
    train_sub = train_idx[(cycles[train_idx] % INNER_SUBSAMPLE) == 0]
    rows = []
    for w in widths:
        starts = np.arange(0, Q_MAX - w + 1e-9, START_STEP)
        feats = {s: window_features(g, float(s), float(s + w)).to_numpy(dtype=float) for s in starts}
        X_tr = np.concatenate([feats[s][train_sub] for s in starts])
        y_tr = np.tile(y_all[train_sub], len(starts))
        model = xgb.XGBRegressor(**XGB_PARAMS).fit(X_tr, y_tr)
        per_start = [mean_abs(y_all[test_idx], model.predict(feats[s][test_idx])) for s in starts]
        rows.append({"width": w, "n_starts": len(starts), "test_mae_mean_over_starts": np.mean(per_start),
                     "test_mae_min": np.min(per_start), "test_mae_max": np.max(per_start),
                     "test_mae_start0": per_start[0]})
        print(f"  position-agnostic W={w}: mean test MAE over {len(starts)} starts "
              f"{np.mean(per_start):.4f} (range {np.min(per_start):.4f}-{np.max(per_start):.4f})")
    return pd.DataFrame(rows)


def secondary_label(g: Grid) -> pd.DataFrame:
    """Anchored windows (start 0) with the label dq / 1100 mAh (nominal), README split."""
    y = (g.meta.dq / NOMINAL_MAH).to_numpy()
    groups = g.meta.cell_id.to_numpy()
    train_idx, test_idx = cell_split(groups)
    rows = []
    for w in WIDTHS:
        X = window_features(g, 0.0, float(w)).to_numpy(dtype=float)
        rows.append({"width": w, **{f"test_{k}": v for k, v in
                                    metrics(y[test_idx], _fit_predict(X, y, train_idx, test_idx)).items()}})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Data inspection
# ─────────────────────────────────────────────────────────────────────────────

def inspect(g: Grid) -> dict:
    m = g.meta
    first = (m.cycle == m.first_dq_cycle).to_numpy()
    last = m.index.isin(m.groupby("cell_id").cycle.idxmax())
    out = {"v_max_dis": float(m.v_max_dis.max()), "v_first_median": float(m.v_first.median()),
           "v_min_dis_median": float(m.v_min_dis.median()),
           "v_charge_max_median": float(np.median(g.CH[:, 0])),
           "i_charge_cc_median": float(np.median(g.CH[:, 1])),
           "q_total_min": float(m.q_total.min())}
    # Plateau: voltage drop and slope between 100 and 400 mAh (inside stage 0) on first cycles
    i100, i400 = int(100 / Q_STEP), int(400 / Q_STEP)
    drop = (g.V[first, i100] - g.V[first, i400]) * 1000
    out["plateau_drop_mV_100_400"] = {"median": float(np.median(drop)), "min": float(drop.min()),
                                      "max": float(drop.max())}
    # Same state of charge, different current: first-cycle voltage at 200 mAh by stage-0 current
    i200 = int(200 / Q_STEP)
    cur = np.round(g.I[first, i200] / 1100) * 1.1
    out["v200_by_current"] = {f"{c:.1f}": float(np.median(g.V[first, i200][cur == c]))
                              for c in np.unique(cur)}
    # Non-monotonic voltage at stage boundaries
    dv = g.B[:, :2, 2] - g.B[:, :2, 1]
    di = g.B[:, :2, 3] - g.B[:, :2, 4]
    out["frac_cycles_v_rises_at_a_boundary"] = float((dv > 0).any(1).mean())
    big = np.abs(di) >= 500
    r = dv[big] / di[big] * 1e6
    out["boundary_r_mohm"] = {"median": float(np.median(r)), "p5": float(np.percentile(r, 5)),
                              "p95": float(np.percentile(r, 95))}
    # Knee entering the window late in life: V at 850 mAh, first vs last cycle
    i850 = int(850 / Q_STEP)
    out["v850_first_median"] = float(np.median(g.V[first, i850]))
    out["v850_last_median"] = float(np.median(g.V[last, i850]))
    out["v850_last_min"] = float(g.V[last, i850].min())
    # First-cycle offset: mean voltage of the [0, 200] mAh window, cycle 1 minus median of cycles 2-11
    i200 = int(200 / Q_STEP)
    vmean = g.V[:, :i200 + 1].mean(1)
    pos = m.groupby("cell_id", sort=False).cumcount().to_numpy()
    c1 = pd.Series(vmean[pos == 0], index=m.cell_id[pos == 0].to_numpy())
    early = pd.Series(vmean[(pos >= 1) & (pos <= 10)]).groupby(m.cell_id[(pos >= 1) & (pos <= 10)].to_numpy()).median()
    off = (c1 - early) * 1000
    out["first_cycle_offset"] = (
        f"the mean voltage of the [0, 200] mAh window on cycle 1 minus the median of cycles 2-11 is "
        f"{off.median():+.1f} mV (median over cells), negative in {(off < 0).mean():.0%} of cells, "
        f"largest {off.abs().max():.0f} mV (cell {off.abs().idxmax()}).")
    # Stage boundary positions (should be protocol-fixed)
    out["boundary_q"] = {k: (float(np.nanmin(g.B[:, k, 0])), float(np.nanmax(g.B[:, k, 0])))
                         for k in range(N_BOUNDARIES)}
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 5. Figures
# ─────────────────────────────────────────────────────────────────────────────

def _style(ax):
    ax.grid(color=C_GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C_MUTED)
    ax.tick_params(colors=C_MUTED, labelcolor=C_TEXT)


def fig_discharge_curves(path: Path, cells=("1-1", "3-4")):
    fig, axes = plt.subplots(2, len(cells), figsize=(12, 8), sharex=True)
    for col, cid in enumerate(cells):
        with open(RAW_DIR / f"{cid}.pkl", "rb") as f:
            cell = next(iter(pickle.load(f).values()))
        ks = sorted(cell["data"])
        q0 = cell["dq"][ks[0]]
        for j, frac in enumerate(np.linspace(0, 1, 6)):
            cyc = ks[int(frac * (len(ks) - 1))]
            t, i, v, q, stage, _ = discharge_curve(cell["data"][cyc])
            lab = f"cycle {cyc}, SOH {cell['dq'][cyc] / q0:.2f}"
            axes[0, col].plot(q, v, color=BLUES[j], lw=1.4, label=lab)
            for k in range(4):
                mk = stage == k
                qg = np.arange(np.ceil(q[mk][0] / 5) * 5 + 10, q[mk][-1] - 10, 5.0)
                if len(qg) < 6:
                    continue
                vg = np.interp(qg, q[mk], v[mk])
                d = (vg[3:] - vg[:-3]) / 15 * 1e5
                axes[1, col].plot(qg[3:] - 7.5, d, color=BLUES[j], lw=1.2)
        axes[0, col].set_title(f"Cell {cid}: voltage during discharge", color=C_TEXT, loc="left")
        axes[1, col].set_title("dV/dQ within each stage (mV per 100 mAh)", color=C_TEXT, loc="left")
        axes[0, col].set_ylim(1.9, 3.6)
        axes[1, col].set_ylim(-150, 5)
        axes[0, col].set_ylabel("Voltage (V)", color=C_TEXT)
        axes[1, col].set_xlabel("Charge removed since full charge (mAh)", color=C_TEXT)
        for ax in axes[:, col]:
            _style(ax)
            ax.axvspan(0, Q_MAX, color="#efefef", zorder=0)
            for qb in (417, 637, 857):
                ax.axvline(qb, color=C_MUTED, lw=0.7, ls=":")
        axes[0, col].text(210, 3.52, "window domain (0-850 mAh)", ha="center", color=C_MUTED, fontsize=9)
        axes[0, col].legend(fontsize=8, frameon=False, loc="lower left", labelcolor=C_TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_mae_vs_width(res: pd.DataFrame, sel: pd.DataFrame, phase1_full: float, path: Path):
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    names = {"window": "window features", "window + ref": "window + commissioning fingerprint"}
    for (key, label), color in zip(names.items(), C_SERIES[:2]):
        a = res[(res.features == key) & (res.start == 0)].sort_values("width")
        ax.plot(a.width, a.gkf_mae_mean, color=color, lw=2, marker="o", ms=8, markeredgecolor="white",
                markeredgewidth=2, label=f"{label}, window starts at full charge")
        ax.fill_between(a.width, a.gkf_mae_mean - a.gkf_mae_std, a.gkf_mae_mean + a.gkf_mae_std,
                        color=color, alpha=0.15, lw=0)
        s = sel[sel.features == key].sort_values("width")
        ax.plot(s.width, s.gkf_mae_mean, color=color, lw=1.5, ls="--", marker="o", ms=5,
                label=f"{label}, best start (deeper in the discharge)")
    ax.axhline(phase1_full, color=C_MUTED, lw=1, ls=":")
    ax.text(WIDTHS[-1], phase1_full, f"Phase 1 full-discharge XGBoost ({phase1_full:.4f})", va="bottom",
            ha="right", color=C_MUTED, fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xticks(WIDTHS)
    ax.set_xticklabels([f"{w}\n({w / NOMINAL_MAH:.0%})" for w in WIDTHS])
    ax.minorticks_off()
    ax.set_xlabel("Window width, mAh (share of 1.1 Ah nominal capacity)", color=C_TEXT)
    ax.set_ylabel("SOH MAE, GroupKFold(5) mean (band: ± std)", color=C_TEXT)
    ax.set_title("SOH error vs. window width", color=C_TEXT, loc="left")
    ax.set_ylim(0, None)
    _style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=C_TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_heatmap(res: pd.DataFrame, path: Path):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    feats = [("window", "window features"), ("window + ref", "window + commissioning fingerprint")]
    piv = {k: res[res.features == k].pivot(index="width", columns="start", values="gkf_mae_mean") for k, _ in feats}
    vmin = min(np.nanmin(p.to_numpy()) for p in piv.values())
    vmax = max(np.nanmax(p.to_numpy()) for p in piv.values())
    fig, axes = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True)
    for ax, (key, label) in zip(axes, feats):
        d = piv[key]
        im = ax.imshow(d.to_numpy(), aspect="auto", cmap=cmap, origin="lower", vmin=vmin, vmax=vmax)
        ax.set_yticks(range(d.shape[0]), [f"{w}" for w in d.index])
        for (r, c), v in np.ndenumerate(d.to_numpy()):
            if np.isfinite(v):
                ax.text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > vmin + 0.6 * (vmax - vmin) else C_TEXT)
        ax.set_ylabel("Window width (mAh)", color=C_TEXT)
        ax.set_title(label[0].upper() + label[1:], color=C_TEXT, loc="left")
    axes[-1].set_xticks(range(d.shape[1]), [f"{c:.0f}" for c in d.columns])
    axes[-1].set_xlabel("Window start, mAh removed since full charge", color=C_TEXT)
    cb = fig.colorbar(im, ax=axes, pad=0.02, shrink=0.9)
    cb.set_label("SOH MAE, GroupKFold(5) mean", color=C_TEXT)
    fig.suptitle("SOH error by window start and width", color=C_TEXT, x=0.08, ha="left", y=0.95)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Report
# ─────────────────────────────────────────────────────────────────────────────

def smallest(d: pd.DataFrame, col: str, target: float):
    d = d[d[col] <= target].sort_values(["width", "start"])
    return None if d.empty else d.iloc[0]


def write_report(g, ins, res, sel, agn, shift, sec, phase1, path: Path):
    m = g.meta
    groups = m.cell_id.to_numpy()
    train_idx, test_idx = cell_split(groups)
    anch = res[res.start == 0].sort_values(["features", "width"])
    L = ["# Phase 2 - SOH from partial discharge windows", "",
         "Generated by `python experiments/partial_window.py` (seed 42). Every number below comes "
         "from that run.", ""]

    L += ["## 1. What the discharge data look like", "",
          f"- Charging is identical for all cells: constant current at {ins['i_charge_cc_median'] / 1000:.1f} A, "
          f"then constant current / constant voltage up to {ins['v_charge_max_median']:.2f} V. Discharge starts "
          f"at {ins['v_first_median']:.2f} V (median first sample, max {ins['v_max_dis']:.2f} V) and ends at the "
          f"cutoff (median minimum {ins['v_min_dis_median']:.2f} V). A 3.6 V charge limit, a ~2 V cutoff and the "
          "flat plateau below are the LFP/graphite signature.",
          f"- **Flat plateau.** On first cycles the voltage falls only {ins['plateau_drop_mV_100_400']['median']:.0f} mV "
          f"(range {ins['plateau_drop_mV_100_400']['min']:.0f}-{ins['plateau_drop_mV_100_400']['max']:.0f} mV) between "
          f"100 and 400 mAh removed, i.e. over 27 % of nominal capacity.",
          "- **Multi-stage current protocol, fixed in charge.** Stage boundaries sit at the same charge "
          "removed in every cycle: "
          + ", ".join(f"{lo:.0f}-{hi:.0f} mAh" for lo, hi in ins["boundary_q"].values())
          + " (stages 0|1, 1|2, 2|3). Stage currents differ per cell (1.1-5.5 A); stage 3 is 2.2 A to cutoff.",
          "- **Current moves the voltage more than state of charge does.** At the same 200 mAh removed, the "
          "median first-cycle voltage is "
          + ", ".join(f"{v:.3f} V at {c} A" for c, v in ins["v200_by_current"].items())
          + f" (stage-0 current), a {1000 * (max(ins['v200_by_current'].values()) - min(ins['v200_by_current'].values())):.0f} mV "
          "spread, versus the plateau drop above. Each stage boundary has a ~6 s unrecorded pause and a current "
          f"step; in {ins['frac_cycles_v_rises_at_a_boundary']:.2%} of cycles the voltage *rises* at a boundary, so "
          "the discharge voltage is not monotonic. The apparent resistance across a boundary (voltage jump / "
          f"current step, steps >= 0.5 A, includes the pause's relaxation) is {ins['boundary_r_mohm']['median']:.0f} mΩ "
          f"(median; 5-95 %: {ins['boundary_r_mohm']['p5']:.0f} to {ins['boundary_r_mohm']['p95']:.0f} mΩ).",
          f"- **Where health shows up before the cutoff.** The plateau slope (dV/dQ) steepens and the plateau "
          f"sinks as cells age (figure below). Late in life the end-of-discharge knee moves into the window "
          f"domain: the voltage at 850 mAh removed has a median of {ins['v850_first_median']:.2f} V on first cycles "
          f"and {ins['v850_last_median']:.2f} V on last cycles (lowest {ins['v850_last_min']:.2f} V).",
          "", "![Discharge curves](figures/discharge_curves.png)", ""]

    L += ["## 2. Window definition", "",
          "**Choice: windows in charge removed since the last full charge, `[start, start + width]` mAh, "
          f"entirely inside 0-{Q_MAX:.0f} mAh.** Reasons:",
          "",
          "1. *Voltage windows `[V_low, V_high]` are ill-posed here.* The plateau is so flat that a few mV "
          "cover tens of percent of capacity, while current steps shift the voltage by more than that and "
          "make it non-monotonic. The same voltage interval would map to different charge ranges depending "
          "on the cell's protocol and resistance, and could be crossed several times in one discharge.",
          "2. *Charge, not time.* Stage currents range from 1.1 to 5.5 A, so a fixed-duration segment "
          "covers up to 5x different charge across cells. The protocol itself switches stages at fixed "
          "charge, so charge-based windows are comparable across all cells.",
          f"3. *No hidden full-cycle information.* Every cycle delivers at least {ins['q_total_min']:.0f} mAh "
          f"(coulomb count), so every window up to {Q_MAX:.0f} mAh exists in every cycle, never touches the "
          "cutoff, and its availability does not depend on health.",
          "4. *Realistic anchor.* Delivery vans charge to full at the depot, so the main result uses windows "
          "that start at the beginning of a discharge from full charge (width = depth of discharge). Windows "
          "further in are also swept; locating them needs the BMS's count of charge removed since full charge, "
          "and Section 5 tests what an error in that count, or no position information at all, does.",
          "",
          "Per-window features, all computed from grid points inside the window (5 mAh grid): 11 voltage "
          "points across the window; mean, std and total drop of V; mean current and number of stages; per "
          "constant-current stage the mean voltage, current, slope and curvature of V(q); dV/dQ (min, median, "
          "at window end) and incremental capacity dQ/dV (peak height, voltage and position); voltage jump, "
          "current step and apparent resistance at each stage boundary strictly inside the window. ΔQ inside "
          "the window equals the width by construction, so it is not a feature.",
          f"The *window + ref* set appends each feature's change since the cell's commissioning fingerprint: "
          f"the median of the same window's features over its first {REF_CYCLES} cycles, computed causally "
          "(cycle p uses only cycles up to p). A single first cycle is not used as the reference because its "
          f"voltages are systematically offset from the following cycles: {ins['first_cycle_offset']}",
          f"Widths: {WIDTHS} mAh; starts every {START_STEP} mAh; {res[['width', 'start']].drop_duplicates().shape[0]} "
          "windows. XGBoost uses the notebook hyperparameters.", ""]


    def tbl(d):
        return pd.DataFrame({
            "Width (mAh)": d.width.astype(int),
            "Share of nominal": [f"{w / NOMINAL_MAH:.0%}" for w in d.width],
            "Window (mAh)": [f"{s:.0f}-{e:.0f}" for s, e in zip(d.start, d.end)],
            "Depth reached": [f"{e / NOMINAL_MAH:.0%}" for e in d.end],
            "Test MAE": d.test_mae, "Test RMSE": d.test_rmse,
            "GKF(5) MAE": [f"{a:.4f} ± {b:.4f}" for a, b in zip(d.gkf_mae_mean, d.gkf_mae_std)],
            "GKF(5) RMSE": [f"{a:.4f} ± {b:.4f}" for a, b in zip(d.gkf_rmse_mean, d.gkf_rmse_std)],
            "Per-cell MAE": [f"{a:.4f} ± {b:.4f}" for a, b in zip(d.cell_mae_mean, d.cell_mae_std)],
            "Naive in window, test MAE": d.naive_test_mae,
        })

    L += ["## 3. Results", "",
          f"README split ({len(np.unique(groups[train_idx]))} train / {len(np.unique(groups[test_idx]))} test "
          "cells) and GroupKFold(5) over all 77 cells (mean ± std over folds); per-cell MAE = mean ± std over "
          "cells of each cell's out-of-fold MAE. *Depth reached* = window end as a share of the 1.1 Ah nominal "
          "capacity, i.e. how deep the discharge must go before the window is complete.", "",
          "### 3.1 Windows that start at full charge (main result)", "",
          "Width = depth of discharge. These windows need no coulomb counter to be located: the window "
          "starts where the discharge current switches on.", "",
          "**Window features:**", "", df_to_markdown(tbl(anch[anch.features == "window"])), "",
          "**Window + commissioning fingerprint:**", "", df_to_markdown(tbl(anch[anch.features == "window + ref"])), "",
          "### 3.2 Best start position for each width", "",
          "Start chosen by GroupKFold(5) on the 61 training cells only (every 4th cycle), then evaluated. "
          "Short windows do best deep in the discharge, where the end-of-discharge knee appears late in life; "
          "using them requires the discharge to reach that depth and an accurate count of the charge removed "
          "since full charge (Section 5).", "",
          "**Window features:**", "", df_to_markdown(tbl(sel[sel.features == "window"])), "",
          "**Window + commissioning fingerprint:**", "", df_to_markdown(tbl(sel[sel.features == "window + ref"])), "",
          "![MAE vs width](figures/partial_window_mae_vs_width.png)", "",
          "![MAE heatmap](figures/partial_window_heatmap.png)", ""]

    L += ["## 4. How much of a discharge is needed?", "",
          "Smallest window that reaches each target MAE, on the README test cells and as GroupKFold(5) mean.", "",
          "**Starting at full charge** (width = depth of discharge):", ""]
    rows = []
    for tgt in MAE_TARGETS:
        row = {"Target MAE": f"{tgt:.4f}"}
        for feat in ("window", "window + ref"):
            for col, lab in (("test_mae", "test"), ("gkf_mae_mean", "GKF")):
                s = smallest(anch[anch.features == feat], col, tgt)
                row[f"{feat} ({lab})"] = "not reached" if s is None else f"{s.width:.0f} mAh ({s.width / NOMINAL_MAH:.0%})"
        rows.append(row)
    L += [df_to_markdown(pd.DataFrame(rows)), "",
          "**Best start position** (window, and the depth the discharge must reach):", ""]
    rows = []
    for tgt in MAE_TARGETS:
        row = {"Target MAE": f"{tgt:.4f}"}
        for feat in ("window", "window + ref"):
            for col, lab in (("test_mae", "test"), ("gkf_mae_mean", "GKF")):
                s = smallest(sel[sel.features == feat], col, tgt)
                row[f"{feat} ({lab})"] = "not reached" if s is None else \
                    f"{s.width:.0f} mAh at {s.start:.0f}-{s.end:.0f} (depth {s.end / NOMINAL_MAH:.0%})"
        rows.append(row)
    L += [df_to_markdown(pd.DataFrame(rows)), ""]
    L += _findings(res, sel, anch, shift, phase1)

    shift_cols = [c for c in shift.columns if c.startswith("shift_")]
    shift_tbl = pd.DataFrame({"Features": shift.features, "Width (mAh)": shift.width.astype(int),
                              "Window (mAh)": [f"{s}-{s + w}" for s, w in zip(shift.start, shift.width)]})
    for c in sorted(shift_cols, key=lambda c: int(c.split("_")[1])):
        shift_tbl[f"Test MAE, shift {int(c.split('_')[1]):+d} mAh"] = shift[c]
    L += ["## 5. Robustness checks", "",
          "**Coulomb-counter error.** A window that does not start at full charge is located by counting the "
          "charge removed since full charge. Here each CV-selected window is trained at its true position and "
          "tested on windows displaced by the shown amount (10 mAh = 0.9 % of nominal); with the fingerprint, "
          "the fingerprint stays at the true position (worst case). Empty cells: shifted window leaves 0-850 mAh.", "",
          df_to_markdown(shift_tbl), "",
          "**Position unknown.** One model per width trained on windows from all start positions pooled, with "
          "no information about where the window sits; README split, test MAE over start positions:", "",
          df_to_markdown(pd.DataFrame({
              "Width (mAh)": agn.width.astype(int), "Starts pooled": agn.n_starts.astype(int),
              "Mean test MAE over starts": agn.test_mae_mean_over_starts,
              "Best start": agn.test_mae_min, "Worst start": agn.test_mae_max,
              "Start 0": agn.test_mae_start0})), "",
          "**Secondary label `dq / 1100 mAh`** (nominal-capacity normalisation, no first-cycle reference; "
          "windows starting at full charge, window features, README split):", "",
          df_to_markdown(pd.DataFrame({"Width (mAh)": sec.width.astype(int), "Test MAE": sec.test_mae,
                                       "Test RMSE": sec.test_rmse})), ""]

    L += ["## 6. Caveats", "",
          "- Lab protocol: every window is part of a constant-current discharge from a full charge, with "
          "1.1-5.5 A steps at fixed charge points and controlled conditions. Field current is variable, "
          "includes regeneration and rests, and temperature varies; absolute MAEs will be optimistic for "
          "vehicle data.",
          "- Neighbouring cycles of one cell are nearly identical; cells, not cycles, are the unit of "
          "generalisation (cell-level splits), and GroupKFold std is over 5 folds. Differences between "
          "neighbouring widths that are smaller than the fold std are not meaningful.",
          "- The label divides by each cell's first-cycle capacity (CV 1.29 % across cells, Phase 1) and the "
          "first cycle is atypical (Section 2); no window feature can see that reference, which bounds the "
          "achievable MAE.",
          "- An LSTM on the raw window was not trained (optional in the plan).", ""]
    path.write_text("\n".join(L))


def _findings(res, sel, anch, shift, phase1) -> list[str]:
    a = anch[anch.features == "window"].set_index("width")
    ar = anch[anch.features == "window + ref"].set_index("width")
    w = sel[sel.features == "window"].set_index("width")
    wr = sel[sel.features == "window + ref"].set_index("width")
    full = phase1["3"]
    beat = a[a.test_mae < full].index.min()
    beat_r = ar[ar.test_mae < full].index.min()
    worst_shift = shift[[c for c in shift.columns if c.startswith("shift_") and c != "shift_0"]].max(axis=1)
    sh = shift.assign(worst=worst_shift)
    sh_small = sh[sh.width == WIDTHS[0]]
    L = ["**Findings:**", "",
         f"- *Starting at full charge*, error falls with depth of discharge: window features give test MAE "
         f"{a.loc[25, 'test_mae']:.4f} at 25 mAh, {a.loc[100, 'test_mae']:.4f} at 100 mAh, "
         f"{a.loc[200, 'test_mae']:.4f} at 200 mAh, {a.loc[400, 'test_mae']:.4f} at 400 mAh and "
         f"{a.loc[850, 'test_mae']:.4f} at 850 mAh. Adding the commissioning fingerprint: "
         f"{ar.loc[25, 'test_mae']:.4f}, {ar.loc[100, 'test_mae']:.4f}, {ar.loc[200, 'test_mae']:.4f}, "
         f"{ar.loc[400, 'test_mae']:.4f}, {ar.loc[850, 'test_mae']:.4f} (GroupKFold "
         f"{ar.loc[200, 'gkf_mae_mean']:.4f} ± {ar.loc[200, 'gkf_mae_std']:.4f} at 200 mAh).",
         f"- The Phase 1 full-discharge XGBoost had test MAE {full:.4f}. A window from full charge beats it "
         f"from {beat:.0f} mAh ({beat / NOMINAL_MAH:.0%} of nominal) with window features and from "
         f"{beat_r:.0f} mAh ({beat_r / NOMINAL_MAH:.0%}) with the fingerprint, without using any full-discharge "
         "quantity.",
         f"- *Best position for a given width*: short windows deep in the discharge are the most informative. "
         f"A {WIDTHS[0]} mAh window at {w.loc[WIDTHS[0], 'start']:.0f}-{w.loc[WIDTHS[0], 'end']:.0f} mAh gives test MAE "
         f"{w.loc[WIDTHS[0], 'test_mae']:.4f} ({wr.loc[WIDTHS[0], 'test_mae']:.4f} with the fingerprint), but the "
         f"discharge must first reach {w.loc[WIDTHS[0], 'end'] / NOMINAL_MAH:.0%} depth, and a "
         "coulomb-count error of up to 20 mAh raises its test MAE to "
         f"{sh_small[sh_small.features == 'window'].worst.iloc[0]:.4f} (window) / "
         f"{sh_small[sh_small.features == 'window + ref'].worst.iloc[0]:.4f} (fingerprint).",
         f"- The naive estimator restricted to a window carries no information: inside a charge-defined "
         f"window the charge is fixed, its ratio to the first cycle averages {res.naive_ratio_test_mean.mean():.4f}, "
         f"and its test MAE is {res.naive_test_mae.min():.4f}-{res.naive_test_mae.max():.4f} for every window "
         f"(constant predictor in Phase 1: {phase1['0']:.4f}).", ""]
    return L


# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--reuse-sweep", action="store_true",
                    help="load reports/partial_window_metrics.csv instead of re-running the sweep")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()
    np.random.seed(SEED)

    if CACHE_PATH.exists() and not args.rebuild_cache:
        print(f"Using cached grid {CACHE_PATH.relative_to(ROOT)}")
        g = Grid.load(CACHE_PATH)
    else:
        g = Grid.build(args.raw_dir, args.workers)
        g.save(CACHE_PATH)

    ref = PROCESSED_DIR / "features.csv"
    if ref.exists():
        f = pd.read_csv(ref, usecols=["cell_id", "soh"])
        same = (f.cell_id.astype(str).to_numpy() == g.meta.cell_id.to_numpy()).all() and \
            np.allclose(f.soh.to_numpy(), g.meta.soh.to_numpy())
        print(f"Row order and labels identical to features.csv: {same}")

    ins = inspect(g)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig_discharge_curves(FIGURES_DIR / "discharge_curves.png")

    metrics_path = REPORTS_DIR / "partial_window_metrics.csv"
    if args.reuse_sweep and metrics_path.exists():
        print(f"Reusing sweep results from {metrics_path.relative_to(ROOT)}")
        res = pd.read_csv(metrics_path)
    else:
        res = run_sweep(g)
        res.to_csv(metrics_path, index=False, float_format="%.6f")
    sel = select_positions(res)
    print("Coulomb-counter error check ...")
    shift = anchor_shift(g, sel)
    print("Position-agnostic check ...")
    agn = position_agnostic(g)
    print("Secondary label ...")
    sec = secondary_label(g)

    p1 = pd.read_csv(REPORTS_DIR / "leakage_audit_metrics.csv", dtype={"key": str})
    phase1 = p1[p1.subset == "all_cycles"].set_index("key").test_mae.to_dict()

    shift.to_csv(REPORTS_DIR / "partial_window_shift.csv", index=False, float_format="%.6f")
    fig_mae_vs_width(res, sel, phase1["3"], FIGURES_DIR / "partial_window_mae_vs_width.png")
    fig_heatmap(res, FIGURES_DIR / "partial_window_heatmap.png")
    write_report(g, ins, res, sel, agn, shift, sec, phase1, REPORTS_DIR / "partial_window.md")
    print(f"Wrote {REPORTS_DIR / 'partial_window.md'}")


if __name__ == "__main__":
    main()
