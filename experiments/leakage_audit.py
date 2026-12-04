"""
Phase 1 - target-leakage audit.

The SOH label is dq[cycle] / dq[first cycle] (full-discharge capacity ratio), and two
of the deployed features are computed over the FULL discharge:
    i_mean           = mean(|I|)
    cycle_duration_s = t[-1] - t[0]
Since Q = integral |I| dt ~= i_mean * duration, the model may simply be recomputing
the label. This script compares, on the README test cells (and GroupKFold(5)):

  1. Naive baseline (no training): i_mean * duration, normalised by the cell's first cycle
  2. Coulomb counting: trapezoidal integral of |I| dt, normalised the same way
  3. XGBoost, all 7 deployed features (notebook hyperparameters, retrained)
  4. XGBoost without i_mean and cycle_duration_s
  5. XGBoost with only i_mean and cycle_duration_s
plus a few clearly-labelled extra diagnostics (suffix "b"/"r").

Usage (from the repo root):
    python experiments/leakage_audit.py                  # reuse cached cycle table
    python experiments/leakage_audit.py --rebuild-cache  # re-read all raw .pkl files
    python experiments/leakage_audit.py --replicate-device cuda

Outputs:
    data/processed/leakage_cycle_table.parquet  (cache, git-ignored)
    reports/leakage_audit.md
    reports/leakage_audit_metrics.csv
    reports/leakage_audit_per_cell_mae.csv
"""

from __future__ import annotations

import argparse
import os
import pickle
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from common import (FEATURE_COLS, PROCESSED_DIR, RAW_DIR, REPORTS_DIR, SEED,
                    XGB_PARAMS, cell_split, df_to_markdown, group_kfold,
                    list_cell_files, metrics)
from src.features.extract import compute_soh, extract_cycle_features

CACHE_PATH = PROCESSED_DIR / "leakage_cycle_table.parquet"
RENAME = {"Time (s)": "time", "Voltage (V)": "voltage",
          "Current (mA)": "current", "Capacity (mAh)": "capacity"}
REST_THRESHOLD_MA = 50.0   # |I| below this inside a discharge segment counts as rest
N_STAGES = 4               # HUST discharge protocol: discharge_0 .. discharge_3
PAUSE_THRESHOLD_S = 60     # a within-stage time step longer than this is an unrecorded pause


# ─────────────────────────────────────────────────────────────────────────────
# 1. Per-cycle table built straight from the raw .pkl files
# ─────────────────────────────────────────────────────────────────────────────

def _cycle_record(df: pd.DataFrame) -> tuple[dict | None, Counter]:
    """Deployed features + leakage diagnostics for one cycle's discharge segment."""
    d = df[df["Status"].str.contains("discharge", case=False, na=False)]
    if d.empty:
        return None, Counter()

    # Exactly what hust_loader.load_cell feeds to extract_cycle_features
    renamed = d.rename(columns=RENAME)[["time", "voltage", "current", "capacity"]]
    renamed = renamed.reset_index(drop=True)
    rec = extract_cycle_features(renamed)

    t = renamed["time"].to_numpy(dtype=float)
    i_abs = np.abs(renamed["current"].to_numpy(dtype=float))
    v = renamed["voltage"].to_numpy(dtype=float)
    cap = renamed["capacity"].to_numpy(dtype=float)
    status = d["Status"].to_numpy()

    # Contiguous runs of the same Status = protocol stages
    change = np.flatnonzero(status[1:] != status[:-1]) + 1
    starts, ends = np.r_[0, change], np.r_[change, len(status)]

    q_stage_trapz, within_dur = 0.0, 0.0
    dt_counter: Counter = Counter()
    dt_within = []
    for k, (s, e) in enumerate(zip(starts, ends)):
        ts, isg = t[s:e], i_abs[s:e]
        if e - s > 1:
            q_stage_trapz += np.trapezoid(isg, ts) / 3600.0
            within_dur += ts[-1] - ts[0]
            dts = np.diff(ts)
            dt_within.append(dts)
            dt_counter.update(dts.astype(int).tolist())
        if k < N_STAGES:
            rec[f"stage{k}_i"] = float(isg.mean())
            rec[f"stage{k}_dur"] = float(ts[-1] - ts[0])
            # instrument coulomb counter: diagnostics only, never a model input
            rec[f"stage{k}_q"] = float(cap[s] - cap[e - 1])
            rec[f"stage{k}_label"] = str(status[s])
    gaps = t[starts[1:]] - t[ends[:-1] - 1]
    dt_within = np.concatenate(dt_within) if dt_within else np.array([0.0])
    vals, counts = np.unique(dt_within, return_counts=True)

    rec.update({
        "q_naive_mAh": rec["i_mean"] * rec["cycle_duration_s"] / 3600.0,
        "q_trapz_mAh": np.trapezoid(i_abs, t) / 3600.0,
        "q_trapz_stage_mAh": q_stage_trapz,
        "q_capcol_mAh": float(cap[0] - cap[-1]),
        "i_timeweighted": q_stage_trapz * 3600.0 / within_dur if within_dur > 0 else np.nan,
        "n_rows": len(t),
        "n_runs": len(starts),
        "gap_s": float(gaps.sum()) if len(gaps) else 0.0,
        "dt_mode": float(vals[counts.argmax()]),
        "frac_dt_mode": float(counts.max() / counts.sum()),
        "dt_max_within": float(dt_within.max()),
        "n_rest_rows": int((i_abs < REST_THRESHOLD_MA).sum()),
        "v_start": float(v[0]),
        "v_end": float(v[-1]),
    })
    return rec, dt_counter


def _process_cell(path: str) -> tuple[pd.DataFrame, Counter]:
    with open(path, "rb") as f:
        raw = pickle.load(f)
    cell = raw[next(iter(raw))]
    cell_id = Path(path).stem
    soh = compute_soh(cell["dq"])
    rul = cell.get("rul", {})
    first_dq_cycle = min(cell["dq"].keys())

    rows, dt_total = [], Counter()
    for cyc in sorted(cell["data"].keys()):
        rec, dtc = _cycle_record(cell["data"][cyc])
        if rec is None:
            continue
        rec.update({"cell_id": cell_id, "cycle": cyc,
                    "soh": soh.get(cyc, np.nan), "rul": rul.get(cyc, np.nan),
                    "dq": cell["dq"].get(cyc, np.nan),
                    "first_dq_cycle": first_dq_cycle})
        rows.append(rec)
        dt_total.update(dtc)
    return pd.DataFrame(rows), dt_total


def build_cycle_table(raw_dir: Path, workers: int) -> tuple[pd.DataFrame, Counter]:
    files = [str(p) for p in list_cell_files(raw_dir)]
    if not files:
        raise SystemExit(f"No .pkl files found under {raw_dir}")
    print(f"Reading {len(files)} raw cell files with {workers} workers ...")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_process_cell, files))
    table = pd.concat([r[0] for r in results], ignore_index=True)
    dt_total = sum((r[1] for r in results), Counter())
    print(f"  {len(table):,} cycles from {table.cell_id.nunique()} cells in {time.time() - t0:.0f}s")
    return table, dt_total


def load_or_build(raw_dir: Path, rebuild: bool, workers: int) -> tuple[pd.DataFrame, Counter]:
    dt_path = CACHE_PATH.with_suffix(".dt.csv")
    if CACHE_PATH.exists() and dt_path.exists() and not rebuild:
        print(f"Using cached cycle table {CACHE_PATH.relative_to(PROCESSED_DIR.parents[1])}")
        dt = pd.read_csv(dt_path)
        return pd.read_parquet(CACHE_PATH), Counter(dict(zip(dt.dt, dt["count"])))
    table, dt_total = build_cycle_table(raw_dir, workers)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(CACHE_PATH, index=False)
    pd.DataFrame(sorted(dt_total.items()), columns=["dt", "count"]).to_csv(dt_path, index=False)
    return table, dt_total


def check_against_features_csv(table: pd.DataFrame) -> str:
    """Confirm our per-cycle features equal the ones the model was trained on."""
    path = PROCESSED_DIR / "features.csv"
    if not path.exists():
        return "data/processed/features.csv not found - skipped."
    ref = pd.read_csv(path)
    if len(ref) != len(table) or not (ref["cell_id"].astype(str).values == table["cell_id"].values).all():
        return f"MISMATCH: features.csv has {len(ref)} rows, cycle table has {len(table)}."
    cols = FEATURE_COLS + ["soh"]
    diff = np.nanmax(np.abs(ref[cols].to_numpy(float) - table[cols].to_numpy(float)))
    nan_ok = (ref[cols].isna().to_numpy() == table[cols].isna().to_numpy()).all()
    return (f"{len(ref):,} rows, identical cell order; max |diff| over {cols} = {diff:.3g}; "
            f"NaN pattern identical: {nan_ok}.")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Assumption checks behind the naive baseline
# ─────────────────────────────────────────────────────────────────────────────

def assumption_checks(t: pd.DataFrame, dt_total: Counter) -> dict:
    out = {}
    # Label identity with the instrument's capacity column
    out["label_vs_capcol_max_abs_mAh"] = float((t.dq - t.q_capcol_mAh).abs().max())

    # Sampling uniformity (within-stage time steps)
    total = sum(dt_total.values())
    out["dt_hist"] = {int(k): v / total for k, v in sorted(dt_total.items())}
    out["frac_dt_mode_median"] = float(t.frac_dt_mode.median())
    out["frac_dt_mode_min"] = float(t.frac_dt_mode.min())
    out["dt_max_within_max"] = float(t.dt_max_within.max())
    out["paused_cycles"] = t.loc[t.dt_max_within > PAUSE_THRESHOLD_S,
                                 ["cell_id", "cycle", "dt_max_within", "cycle_duration_s", "dq"]]
    rel_i = (t.i_mean - t.i_timeweighted) / t.i_timeweighted
    out["i_mean_vs_timeweighted_rel"] = {
        "median": float(rel_i.median()), "p5": float(rel_i.quantile(0.05)),
        "p95": float(rel_i.quantile(0.95)), "max_abs": float(rel_i.abs().max())}

    # Rest segments / gaps inside the discharge
    out["n_rest_rows_total"] = int(t.n_rest_rows.sum())
    out["frac_cycles_with_rest_rows"] = float((t.n_rest_rows > 0).mean())
    out["n_runs_counts"] = {int(k): int(v) for k, v in t.n_runs.value_counts().sort_index().items()}
    out["gap_s_median"] = float(t.gap_s.median())
    out["gap_s_max"] = float(t.gap_s.max())
    out["gap_frac_of_duration_median"] = float((t.gap_s / t.cycle_duration_s).median())
    labels = Counter()
    for k in range(N_STAGES):
        labels.update(t[f"stage{k}_label"].dropna().unique().tolist())
    out["stage_labels"] = sorted(labels)

    # How each charge estimate relates to the label capacity
    for col in ["q_naive_mAh", "q_trapz_mAh", "q_trapz_stage_mAh"]:
        rel = (t[col] - t.dq) / t.dq
        out[f"{col}_vs_dq_rel"] = {"median": float(rel.median()),
                                   "p5": float(rel.quantile(0.05)),
                                   "p95": float(rel.quantile(0.95)),
                                   "n_gt_2pct": int((rel.abs() > 0.02).sum())}

    # Protocol structure: stages 0-2 deliver a fixed charge, stage 3 runs to cutoff
    q012 = t.stage0_q + t.stage1_q + t.stage2_q
    out["q_stage012_mean"] = float(q012.mean())
    out["q_stage012_std"] = float(q012.std())
    out["dq_std"] = float(t.dq.std())
    out["q_stage3_std"] = float(t.stage3_q.std())
    proto = (t[t.cycle == t.first_dq_cycle]
             .assign(protocol=lambda x: [
                 "/".join(f"{round(r[f'stage{k}_i'] / 100) / 10:.1f}" for k in range(N_STAGES))
                 for _, r in x.iterrows()])
             .set_index("cell_id")["protocol"])
    out["n_protocols"] = int(proto.nunique())
    first_rows = t[t.cycle == t.first_dq_cycle]
    out["stage_currents_A"] = {k: sorted((first_rows[f"stage{k}_i"] / 1000).round(1).unique().tolist())
                               for k in range(N_STAGES)}

    # Within-cell linearity duration -> capacity
    def within_r(df, col):
        return df.groupby("cell_id").apply(lambda g: g[col].corr(g.dq), include_groups=False)

    clean = t[t.dt_max_within <= PAUSE_THRESHOLD_S]
    for name, col in [("duration", "cycle_duration_s"), ("naive", "q_naive_mAh")]:
        r_c, r_a = within_r(clean, col), within_r(t, col)
        out[f"within_cell_r_{name}_dq"] = {
            "min": float(r_c.min()), "min_cell": r_c.idxmin(), "median": float(r_c.median()),
            "min_all_cycles": float(r_a.min()), "min_all_cycles_cell": r_a.idxmin()}

    # First-cycle (reference) capacity across cells
    first = t[t.cycle == t.first_dq_cycle].set_index("cell_id")
    out["first_cycle_in_table_all_cells"] = bool(len(first) == t.cell_id.nunique())
    q0 = first.dq
    out["q0"] = {"mean": float(q0.mean()), "std": float(q0.std()), "min": float(q0.min()),
                 "max": float(q0.max()), "cv": float(q0.std() / q0.mean()),
                 "range_over_mean": float((q0.max() - q0.min()) / q0.mean())}
    soh_max = t.groupby("cell_id").soh.max()
    out["n_cells_soh_above_1"] = int((soh_max > 1.0 + 1e-9).sum())
    out["soh_max_overall"] = float(soh_max.max())
    last = t.loc[t.groupby("cell_id").cycle.idxmax()]
    out["last_cycle_dq"] = {"mean": float(last.dq.mean()), "min": float(last.dq.min()),
                            "max": float(last.dq.max())}
    out["last_cycle_soh"] = {"min": float(last.soh.min()), "max": float(last.soh.max())}
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 3. Variants
# ─────────────────────────────────────────────────────────────────────────────

def first_cycle_ratio(t: pd.DataFrame, col: str) -> np.ndarray:
    """col / col at the cell's first cycle (same reference as compute_soh)."""
    ref = t.loc[t.cycle == t.first_dq_cycle].set_index("cell_id")[col]
    return (t[col] / t.cell_id.map(ref)).to_numpy()


def make_variants(t: pd.DataFrame) -> list[dict]:
    soh_naive = first_cycle_ratio(t, "q_naive_mAh")
    soh_trapz = first_cycle_ratio(t, "q_trapz_mAh")
    soh_trapz_stage = first_cycle_ratio(t, "q_trapz_stage_mAh")
    no_leak = [c for c in FEATURE_COLS if c not in ("i_mean", "cycle_duration_s")]
    is_first = (t.cycle == t.first_dq_cycle).to_numpy()
    q_naive = t.q_naive_mAh.to_numpy()

    def fixed(pred):
        return lambda tr, te: pred[te]

    def naive_global_q0(tr, te):
        # Same naive charge, but the reference is the median first-cycle value of the
        # TRAINING cells: no per-cell information about the test cell's initial capacity.
        q0 = np.median(q_naive[tr][is_first[tr]])
        return q_naive[te] / q0

    def xgb_on(cols, **overrides):
        X = t[cols].to_numpy(dtype=float)
        y = t.soh.to_numpy()

        def fit_predict(tr, te):
            model = xgb.XGBRegressor(**{**XGB_PARAMS, **overrides})
            model.fit(X[tr], y[tr])
            return model.predict(X[te])
        return fit_predict

    y_all = t.soh.to_numpy()
    return [
        dict(key="0", name="(reference) Constant: mean SOH of training cells", trained=False,
             fn=lambda tr, te: np.full(len(te), y_all[tr].mean())),
        dict(key="1", name="Naive: i_mean x duration / first cycle", trained=False,
             fn=fixed(soh_naive)),
        dict(key="1b", name="(extra) Naive with a global Q0 from training cells", trained=False,
             fn=naive_global_q0),
        dict(key="2", name="Coulomb counting: trapz |I|dt / first cycle", trained=False,
             fn=fixed(soh_trapz)),
        dict(key="2b", name="(extra) Coulomb counting per stage (skips inter-stage gaps)",
             trained=False, fn=fixed(soh_trapz_stage)),
        dict(key="3", name="XGBoost, all 7 deployed features", trained=True,
             fn=xgb_on(FEATURE_COLS), cols=FEATURE_COLS),
        dict(key="4", name="XGBoost without i_mean, cycle_duration_s", trained=True,
             fn=xgb_on(no_leak), cols=no_leak),
        dict(key="5", name="XGBoost with only i_mean, cycle_duration_s", trained=True,
             fn=xgb_on(["i_mean", "cycle_duration_s"]), cols=["i_mean", "cycle_duration_s"]),
        dict(key="5b", name="(extra) as 5, colsample_bytree=1.0", trained=True,
             fn=xgb_on(["i_mean", "cycle_duration_s"], colsample_bytree=1.0),
             cols=["i_mean", "cycle_duration_s"]),
    ]


def _summarise(y, groups, test_idx, pred_test, folds, oof, keep) -> dict:
    """Metrics on the README split, per fold, and per cell, restricted to rows in `keep`."""
    k_test = keep[test_idx]
    split = metrics(y[test_idx][k_test], pred_test[k_test])
    fold_m = [metrics(y[te][keep[te]], oof[te][keep[te]]) for _, te in folds]
    cell_mae = pd.Series(np.abs(oof - y)[keep]).groupby(groups[keep]).mean()
    return {
        "test_mae": split["mae"], "test_rmse": split["rmse"],
        "gkf_mae_mean": np.mean([m["mae"] for m in fold_m]),
        "gkf_mae_std": np.std([m["mae"] for m in fold_m], ddof=1),
        "gkf_rmse_mean": np.mean([m["rmse"] for m in fold_m]),
        "gkf_rmse_std": np.std([m["rmse"] for m in fold_m], ddof=1),
        "cell_mae_mean": cell_mae.mean(), "cell_mae_std": cell_mae.std(ddof=1),
    }, cell_mae


def evaluate(t: pd.DataFrame, variants: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (metrics on all cycles, metrics excluding paused cycles, per-cell OOF MAE)."""
    groups = t.cell_id.to_numpy()
    y = t.soh.to_numpy()
    train_idx, test_idx = cell_split(groups)
    folds = group_kfold(groups, 5)
    keep_all = np.ones(len(t), dtype=bool)
    keep_clean = (t.dt_max_within <= PAUSE_THRESHOLD_S).to_numpy()

    rows_all, rows_clean, per_cell = [], [], {}
    for v in variants:
        t0 = time.time()
        pred_test = v["fn"](train_idx, test_idx)
        oof = np.full(len(t), np.nan)
        for tr, te in folds:
            oof[te] = v["fn"](tr, te)
        head = {"key": v["key"], "variant": v["name"], "trained": v["trained"]}
        m_all, cell_mae = _summarise(y, groups, test_idx, pred_test, folds, oof, keep_all)
        m_clean, _ = _summarise(y, groups, test_idx, pred_test, folds, oof, keep_clean)
        rows_all.append({**head, **m_all})
        rows_clean.append({**head, **m_clean})
        per_cell[v["key"]] = cell_mae
        print(f"  [{v['key']:>2}] test MAE {m_all['test_mae']:.4f} RMSE {m_all['test_rmse']:.4f} | "
              f"GKF5 MAE {m_all['gkf_mae_mean']:.4f}±{m_all['gkf_mae_std']:.4f} | clean test MAE "
              f"{m_clean['test_mae']:.4f} RMSE {m_clean['test_rmse']:.4f} "
              f"({time.time() - t0:.0f}s)  {v['name']}")
    return pd.DataFrame(rows_all), pd.DataFrame(rows_clean), pd.DataFrame(per_cell)


def replicate_notebook(t: pd.DataFrame, device: str) -> dict:
    """Exact notebook protocol (early stopping on the test set) to tie back to the README."""
    groups = t.cell_id.to_numpy()
    train_idx, test_idx = cell_split(groups)
    X = t[FEATURE_COLS].to_numpy(dtype=float)
    y = t.soh.to_numpy()
    model = xgb.XGBRegressor(**{**XGB_PARAMS, "device": device},
                             early_stopping_rounds=30, eval_metric="rmse")
    model.fit(X[train_idx], y[train_idx], eval_set=[(X[test_idx], y[test_idx])], verbose=False)
    m = metrics(y[test_idx], model.predict(X[test_idx]))
    m.update(best_iteration=int(model.best_iteration), device=device)
    return m


def trees_using_both(t: pd.DataFrame) -> dict[float, int]:
    """How many of the 500 trees split on BOTH i_mean and cycle_duration_s (variants 5 / 5b).

    With 2 features, colsample_bytree=0.8 leaves one feature per tree, so the ensemble is
    additive f(i_mean) + g(duration) and cannot represent their product."""
    groups = t.cell_id.to_numpy()
    train_idx, _ = cell_split(groups)
    X = t[["i_mean", "cycle_duration_s"]].to_numpy(dtype=float)
    out = {}
    for cs in (0.8, 1.0):
        model = xgb.XGBRegressor(**{**XGB_PARAMS, "colsample_bytree": cs})
        model.fit(X[train_idx], t.soh.to_numpy()[train_idx])
        d = model.get_booster().trees_to_dataframe()
        out[cs] = int((d[d.Feature != "Leaf"].groupby("Tree").Feature.nunique() == 2).sum())
    return out


def shap_ranking(t: pd.DataFrame) -> pd.Series:
    """Mean |SHAP| of the all-features model on the test cells (XGBoost's exact TreeSHAP)."""
    groups = t.cell_id.to_numpy()
    train_idx, test_idx = cell_split(groups)
    X = t[FEATURE_COLS].to_numpy(dtype=float)
    model = xgb.XGBRegressor(**XGB_PARAMS).fit(X[train_idx], t.soh.to_numpy()[train_idx])
    contrib = model.get_booster().predict(xgb.DMatrix(X[test_idx]), pred_contribs=True)
    return pd.Series(np.abs(contrib[:, :-1]).mean(axis=0), index=FEATURE_COLS).sort_values(ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Report
# ─────────────────────────────────────────────────────────────────────────────

def write_report(t, checks, res, res_clean, repl, shap_rank, trees, csv_check, path: Path):
    groups = t.cell_id.to_numpy()
    train_idx, test_idx = cell_split(groups)
    test_cells = sorted(np.unique(groups[test_idx]), key=lambda c: tuple(map(int, c.split("-"))))
    r = res.set_index("key")
    c = checks
    ih = c["i_mean_vs_timeweighted_rel"]
    dt_hist = ", ".join(f"{k}s: {v:.1%}" for k, v in c["dt_hist"].items() if v >= 0.0005)

    def results_table(res):
        return pd.DataFrame({
            "#": res.key,
            "Variant": res.variant,
            "Trained": np.where(res.trained, "yes", "no"),
            "Test MAE": res.test_mae, "Test RMSE": res.test_rmse,
            "GKF(5) MAE": [f"{m:.4f} ± {s:.4f}" for m, s in zip(res.gkf_mae_mean, res.gkf_mae_std)],
            "GKF(5) RMSE": [f"{m:.4f} ± {s:.4f}" for m, s in zip(res.gkf_rmse_mean, res.gkf_rmse_std)],
            "Per-cell MAE (OOF)": [f"{m:.4f} ± {s:.4f}"
                                   for m, s in zip(res.cell_mae_mean, res.cell_mae_std)],
        })

    rd, rn = c["within_cell_r_duration_dq"], c["within_cell_r_naive_dq"]
    paused = c["paused_cycles"]
    paused_desc = "; ".join(
        f"cell {p.cell_id} cycle {p.cycle}: {p.dt_max_within:.0f} s gap, duration "
        f"{p.cycle_duration_s:.0f} s (label dq {p.dq:.1f} mAh)"
        f"{' - TEST cell' if p.cell_id in test_cells else ''}" for p in paused.itertuples())

    L = []
    L += ["# Phase 1 - Target-leakage audit", "",
          "Generated by `python experiments/leakage_audit.py` (seed 42). "
          "Every number below comes from that run.", ""]

    L += ["## Setup", "",
          f"- Data: {t.cell_id.nunique()} HUST cells, {len(t):,} discharge cycles, read from "
          "`data/raw/our_data/*.pkl` with the same filtering as `src/features/hust_loader.py`.",
          f"- Check against the training features (`data/processed/features.csv`): {csv_check}",
          "- Label: `soh = dq[cycle] / dq[first cycle]` (`src/features/extract.py`).",
          "- Split: README split, `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)` "
          f"over cells: {len(np.unique(groups[train_idx]))} train cells / {len(test_cells)} test cells "
          f"({len(train_idx):,} / {len(test_idx):,} cycles).",
          f"- Test cells: {', '.join(test_cells)}.",
          "- Also reported: `GroupKFold(5)` (sklearn default, no shuffling): mean ± std over the 5 folds, "
          "and the out-of-fold MAE of each of the 77 cells, mean ± std over cells.",
          "- XGBoost: notebook hyperparameters (`n_estimators=500, learning_rate=0.05, max_depth=4, "
          "subsample=0.8, colsample_bytree=0.8, random_state=42`), CPU `hist`, fixed 500 rounds "
          "(no early stopping, so test cells are never used for model selection).",
          ""]

    L += ["## What the raw data look like", "",
          f"- **The label is the instrument's coulomb counter.** During discharge the `Capacity (mAh)` "
          f"column counts *down* from the charged capacity; `dq` equals "
          f"`capacity[0] - capacity[-1]` of the discharge rows to within "
          f"{c['label_vs_capcol_max_abs_mAh']:.2g} mAh on every cycle.",
          f"- **Multi-stage protocol, only the last stage depends on health.** Every discharge has "
          f"{N_STAGES} constant-current stages (`{'`, `'.join(c['stage_labels'])}`). "
          f"Stages 0-2 always deliver the same charge: {c['q_stage012_mean']:.1f} ± "
          f"{c['q_stage012_std']:.1f} mAh (mean ± std over all cycles), while `dq` has a std of "
          f"{c['dq_std']:.1f} mAh. Stage 3 (constant current down to the ~2 V cutoff) absorbs all of the "
          f"capacity fade (std {c['q_stage3_std']:.1f} mAh).",
          f"- {c['n_protocols']} distinct current protocols across {t.cell_id.nunique()} cells "
          "(rounded stage currents of the first cycle), so every test cell runs a protocol that "
          "never appears in training. Stage currents in A: "
          + "; ".join(f"stage {k}: {v}" for k, v in c["stage_currents_A"].items())
          + ". The health-dependent stage 3 always runs at the same current.",
          f"- Consequence: within a cell, `cycle_duration_s` alone is almost a linear function of the "
          f"label capacity. Pearson r(duration, dq) per cell, excluding paused cycles: median "
          f"{rd['median']:.6f}, min {rd['min']:.6f} (cell {rd['min_cell']}); r(i_mean x duration, dq): "
          f"median {rn['median']:.6f}, min {rn['min']:.6f}. Including the paused cycle, the minimum "
          f"drops to {rd['min_all_cycles']:.3f} (cell {rd['min_all_cycles_cell']}). "
          "`i_mean` identifies the protocol, so the pair pins down the absolute capacity.",
          ""]

    L += ["## Assumption checks for the naive baseline", "",
          "**Is sampling roughly uniform?** Mostly, but not exactly. Within-stage time steps: "
          f"{dt_hist}. The modal step covers a median {c['frac_dt_mode_median']:.1%} of a cycle's steps "
          f"(minimum {c['frac_dt_mode_min']:.1%}); the largest within-stage step is "
          f"{c['dt_max_within_max']:.0f} s. "
          f"{len(paused)} cycle(s) contain a within-stage step longer than {PAUSE_THRESHOLD_S} s, i.e. an "
          f"unrecorded pause in the middle of a stage: {paused_desc}. There `cycle_duration_s` (and any "
          "integral over the full time span) is wildly wrong while the label is normal. Because `i_mean` is a per-sample mean, it differs from the "
          f"time-weighted mean current by a median {ih['median']:+.2%} (5-95 %: {ih['p5']:+.2%} to "
          f"{ih['p95']:+.2%}, worst {ih['max_abs']:.2%}). A constant bias cancels in the first-cycle ratio; "
          "only its change over life matters.",
          "",
          "**Are there rest segments with I ~ 0?** Not inside the recorded discharge rows: "
          f"{c['n_rest_rows_total']} rows with |I| < {REST_THRESHOLD_MA:.0f} mA in total "
          f"({c['frac_cycles_with_rest_rows']:.2%} of cycles have any). But between consecutive stages "
          f"there are unrecorded gaps (the capacity counter does not move across them): median "
          f"{c['gap_s_median']:.0f} s per cycle (max {c['gap_s_max']:.0f} s), i.e. a median "
          f"{c['gap_frac_of_duration_median']:.2%} of `cycle_duration_s`. Runs per discharge: "
          f"{c['n_runs_counts']}. A full-discharge trapezoid integrates across these gaps; the per-stage "
          "trapezoid (variant 2b) does not.",
          "",
          "**Charge estimates vs. label capacity** (relative error, median [5 %, 95 %], "
          "cycles off by more than 2 %): "
          + "; ".join(f"`{k}` {c[f'{k}_vs_dq_rel']['median']:+.2%} "
                      f"[{c[f'{k}_vs_dq_rel']['p5']:+.2%}, {c[f'{k}_vs_dq_rel']['p95']:+.2%}], "
                      f"{c[f'{k}_vs_dq_rel']['n_gt_2pct']}"
                      for k in ["q_naive_mAh", "q_trapz_mAh", "q_trapz_stage_mAh"]) + ".",
          "",
          "**How much does first-cycle capacity vary across cells?** "
          f"`dq[first]` = {c['q0']['mean']:.1f} ± {c['q0']['std']:.1f} mAh (CV {c['q0']['cv']:.2%}), "
          f"range {c['q0']['min']:.1f}-{c['q0']['max']:.1f} mAh ({c['q0']['range_over_mean']:.1%} of the mean). "
          f"{c['n_cells_soh_above_1']} of {t.cell_id.nunique()} cells reach SOH > 1 later in life "
          f"(max {c['soh_max_overall']:.4f}), so the first cycle is a noisy reference. "
          f"Tests end at an absolute capacity, not at a fixed SOH: last-cycle `dq` = "
          f"{c['last_cycle_dq']['min']:.1f}-{c['last_cycle_dq']['max']:.1f} mAh, i.e. last-cycle SOH "
          f"{c['last_cycle_soh']['min']:.3f}-{c['last_cycle_soh']['max']:.3f}.",
          ""]

    L += ["## Results", "",
          "Lower is better. *Test* = README test cells. *GKF(5)* = mean ± std over folds. "
          "*Per-cell MAE (OOF)* = each cell's out-of-fold MAE, mean ± std over 77 cells.", "",
          df_to_markdown(results_table(res)), "",
          f"Same metrics after dropping the {len(paused)} paused cycle(s) listed above "
          f"(within-stage gap > {PAUSE_THRESHOLD_S} s):", "",
          df_to_markdown(results_table(res_clean)), ""]
    if repl is not None:
        L += [f"Replication of the notebook protocol for variant 3 (device `{repl['device']}`, "
              f"early stopping on the test set as in the notebook): MAE {repl['mae']:.4f}, "
              f"RMSE {repl['rmse']:.4f}, best iteration {repl['best_iteration']} of 500. "
              "README states MAE 0.0174 / RMSE 0.0238.", ""]
    L += [f"Trees that split on both `i_mean` and `cycle_duration_s` (README split, 500 trees): "
          f"{trees[0.8]} with `colsample_bytree=0.8` (variant 5), {trees[1.0]} with 1.0 (variant 5b).", ""]
    L += ["Mean |SHAP| of variant 3 on the test cells (XGBoost TreeSHAP): "
          + ", ".join(f"`{k}` {v:.4f}" for k, v in shap_rank.items()) + ".", ""]

    L += ["## Verdict", ""]
    L += _verdict(r, c, shap_rank, trees)
    L += ["", "## Notes for later phases", "",
          "- The notebook's XGBoost used the test cells as `eval_set` for early stopping. "
          + (f"Its best iteration was {repl['best_iteration']} of 500, so the effect on the README number is small, "
             if repl is not None else "")
          + "but the test set should not be used for model selection.",
          "- The README LSTM is not a raw-sequence model: it reads the 7 features of the previous 10 "
          "cycles (including `i_mean` and `cycle_duration_s`, i.e. the previous capacities) and predicts "
          "the next cycle's SOH, and it was also monitored on the test set. Its inputs therefore include the "
          "same two full-discharge features; it was not retrained here, so its share of leakage is unmeasured.",
          "- `soh` is relative to each cell's first cycle, but the features are absolute. A model with "
          "absolute features cannot know a new cell's first-cycle capacity, so part of any model's error "
          "is the cross-cell spread of `dq[first]` (compare variant 1 with 1b).",
          ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


def _verdict(r: pd.DataFrame, c: dict, shap_rank: pd.Series, trees: dict) -> list[str]:
    const, naive, glob_q0 = r.loc["0"], r.loc["1"], r.loc["1b"]
    trapz, trapz_stage = r.loc["2"], r.loc["2b"]
    full, noleak, only2, only2b = r.loc["3"], r.loc["4"], r.loc["5"], r.loc["5b"]
    top2 = list(shap_rank.index[:2])

    info_leak = naive.test_mae < full.test_mae / 5          # no-training formula >> trained model
    model_uses_it = noleak.test_mae > full.test_mae and only2b.test_mae <= full.test_mae
    if info_leak and model_uses_it:
        head = "**Verdict: leakage confirmed.** The deployed model exploits it only partially."
    elif info_leak or model_uses_it:
        head = "**Verdict: partial leakage.**"
    else:
        head = "**Verdict: no clear leakage.**"

    L = [head, ""]
    L.append(
        f"1. *The features contain the label.* With no training at all, `i_mean x cycle_duration_s` "
        f"divided by its first-cycle value reaches test MAE {naive.test_mae:.4f} (GKF(5) "
        f"{naive.gkf_mae_mean:.4f} ± {naive.gkf_mae_std:.4f}), {full.test_mae / naive.test_mae:.0f}x "
        f"lower than the retrained deployed XGBoost ({full.test_mae:.4f}). Proper coulomb counting does "
        f"the same: {trapz.test_mae:.4f} over the full time span, {trapz_stage.test_mae:.4f} per stage. "
        "This is expected from the protocol: stages 0-2 deliver a fixed charge and stage 3 always runs "
        "at the same current, so the discharge duration is a linear function of the capacity.")
    L.append(
        f"2. *The model's skill comes from those two features.* Dropping them raises test MAE from "
        f"{full.test_mae:.4f} to {noleak.test_mae:.4f} (constant predictor: {const.test_mae:.4f}). "
        f"Keeping only them gives {only2b.test_mae:.4f} with `colsample_bytree=1.0`, better than the full "
        f"7-feature model. With the notebook's `colsample_bytree=0.8` the same 2-feature model gets "
        f"{only2.test_mae:.4f}, because {trees[0.8]} of 500 trees see both features: the ensemble is "
        "additive in `i_mean` and duration and cannot form their product. The remaining five features "
        "are also full-discharge statistics, so variant 4 is not leak-free either; it is only a "
        "lower bound on how much the model leans on `i_mean` and duration.")
    L.append(
        f"3. *SHAP agrees.* The two largest mean |SHAP| values of the deployed model are `{top2[0]}` "
        f"({shap_rank.iloc[0]:.4f}) and `{top2[1]}` ({shap_rank.iloc[1]:.4f}); the next is "
        f"`{shap_rank.index[2]}` ({shap_rank.iloc[2]:.4f}).")
    L.append("")
    L.append(
        "Why the deployed model stays far above the naive MAE: the features give the *absolute* "
        "discharge capacity, while the label divides by each cell's first-cycle capacity, which the "
        f"model never sees (CV {c['q0']['cv']:.2%} across cells, range {c['q0']['range_over_mean']:.1%}). "
        f"Using a single reference from the training cells instead of the per-cell one (1b) costs MAE "
        f"{glob_q0.test_mae:.4f}. The deployed XGBoost ({full.test_mae:.4f}) is worse even than that, "
        "which is consistent with the colsample issue above and with every test cell running a "
        "current protocol that is absent from training.")
    L.append("")
    L.append(
        "Practical meaning: the setting needs a complete discharge from full charge to cutoff, and "
        "with that a BMS would simply count coulombs. The README metrics and SHAP ranking therefore "
        "say little about estimating health from real operating data. Phase 2 restricts the inputs "
        "to partial discharge windows.")
    return L


# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--replicate-device", default="cuda",
                    help="device for the notebook replication run ('none' to skip)")
    args = ap.parse_args()
    np.random.seed(SEED)

    table, dt_total = load_or_build(args.raw_dir, args.rebuild_cache, args.workers)
    csv_check = check_against_features_csv(table)
    print("features.csv check:", csv_check)

    checks = assumption_checks(table, dt_total)
    if not checks["first_cycle_in_table_all_cells"]:
        raise SystemExit("First dq cycle missing from the discharge table for some cell.")

    print("Evaluating variants ...")
    res, res_clean, per_cell = evaluate(table, make_variants(table))

    repl = None
    if args.replicate_device != "none":
        try:
            repl = replicate_notebook(table, args.replicate_device)
            print(f"  notebook replication ({args.replicate_device}): {repl}")
        except Exception as e:  # e.g. no GPU
            print(f"  notebook replication skipped: {e}")
    trees = trees_using_both(table)
    print("  trees using both features:", trees)
    shap_rank = shap_ranking(table)
    print("  mean |SHAP|:", shap_rank.round(4).to_dict())

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat([res.assign(subset="all_cycles"), res_clean.assign(subset="excl_paused_cycles")]
              ).to_csv(REPORTS_DIR / "leakage_audit_metrics.csv", index=False, float_format="%.6f")
    per_cell.to_csv(REPORTS_DIR / "leakage_audit_per_cell_mae.csv", float_format="%.6f",
                    index_label="cell_id")
    write_report(table, checks, res, res_clean, repl, shap_rank, trees, csv_check,
                 REPORTS_DIR / "leakage_audit.md")
    print(f"Wrote {REPORTS_DIR / 'leakage_audit.md'}")


if __name__ == "__main__":
    main()
