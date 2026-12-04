"""
Phase 4 - train the partial-window models served by the API (POST /predict_window).

Same setup as Phase 3 (experiments/conformal.py), main calibration draw:
  * windows starting at full charge, widths 100 / 200 / 400 mAh
  * feature sets "window" and "window + ref" (commissioning fingerprint)
  * README test cells (16) held out; the 61 README training cells are split by cell into
    45 for fitting and 16 for calibration (GroupShuffleSplit, 25 %, random_state=42)
  * split conformal at 90 % nominal, cycle-level and cell-level

The test metrics written to the metadata therefore reproduce the readme_split rows of
reports/conformal_metrics.csv (checked at the end of the run).

It also writes app/sample_windows.json: raw samples (time, current, voltage) of the first
400 mAh of discharge for a few README test cells, with the expected model outputs. The
dashboard uses it as demo data and the tests use it to check that the API, which works from
raw samples, reproduces the predictions of the training pipeline, which works from the grid.

Usage (from the repo root; needs the raw data and the grid cache from partial_window.py):
    python experiments/train_window_models.py

Outputs:
    models/window/w{100,200,400}_{window,ref}.json   (XGBoost JSON: text, so the Space needs no binary files)
    models/window/metadata.json
    app/sample_windows.json
"""

from __future__ import annotations

import json
import pickle
from datetime import date

import numpy as np
import pandas as pd
import xgboost as xgb

from common import RAW_DIR, REPORTS_DIR, ROOT, SEED, XGB_PARAMS, cell_split, metrics
from conformal import calibrate, split_train_cal
from partial_window import CACHE_PATH, Grid, add_reference, discharge_curve, window_features

MODEL_DIR = ROOT / "models" / "window"
SAMPLE_PATH = ROOT / "app" / "sample_windows.json"
WIDTHS = [100, 200, 400]
FEATURE_SETS = {"window": False, "ref": True}          # model tag -> uses the fingerprint
ALPHA = 0.1
SAMPLE_CELLS = ["1-1", "4-5", "8-6", "10-5"]           # README test cells, 5.5 / 4.4 / 3.3 / 2.2 A
SAMPLE_WINDOWS_PER_CELL = 50
SAMPLE_Q_MAX = max(WIDTHS)


def model_key(width: int, tag: str) -> str:
    return f"w{width}_{tag}"


def train_models(g: Grid, y, groups, fit, cal, test):
    meta_models, preds = {}, {}
    for width in WIDTHS:
        Xw = window_features(g, 0.0, float(width))
        for tag, use_ref in FEATURE_SETS.items():
            X = add_reference(g, Xw) if use_ref else Xw
            F = X.to_numpy(dtype=float)
            model = xgb.XGBRegressor(**XGB_PARAMS).fit(F[fit], y[fit])
            q = calibrate(np.abs(y[cal] - model.predict(F[cal])), groups[cal], ALPHA)
            pred = model.predict(F)
            resid = np.abs(y[test] - pred[test])
            key = model_key(width, tag)
            path = MODEL_DIR / f"{key}.json"
            model.get_booster().save_model(path)
            Iw = g.I[fit, :int(round(width / 5.0)) + 1].astype(float)
            i_rel = (Iw.max(1) - Iw.min(1)) / Iw.mean(1)
            i_mean, v_start = Xw.i_mean.to_numpy()[fit], Xw.v_p00.to_numpy()[fit]
            meta_models[key] = {
                "file": path.name, "width_mah": width, "fingerprint": use_ref,
                "feature_names": list(X.columns),
                "q_hat": {m: round(float(v), 6) for m, v in q.items()},
                "train_range": {
                    "i_mean_ma": [round(float(i_mean.min()), 1), round(float(i_mean.max()), 1)],
                    "v_start_v": [round(float(v_start.min()), 4), round(float(v_start.max()), 4)],
                    "i_rel_spread_max": round(float(i_rel.max()), 4),
                },
                "test": {**{k: round(v, 6) for k, v in metrics(y[test], pred[test]).items()},
                         "coverage": {m: round(float((resid <= v).mean()), 6) for m, v in q.items()},
                         "interval_width": {m: round(2 * float(v), 6) for m, v in q.items()}},
                "size_bytes": path.stat().st_size,
            }
            preds[key] = pred
            print(f"  {key:10s} test MAE {meta_models[key]['test']['mae']:.4f}  q cycle {q['cycle']:.4f} "
                  f"cell {q['cell']:.4f}  coverage {meta_models[key]['test']['coverage']['cycle']:.3f}  "
                  f"({path.stat().st_size / 1e6:.2f} MB)")
    return meta_models, preds


def check_against_phase3(meta_models):
    """The metadata must reproduce reports/conformal_metrics.csv (readme_split, 90 %)."""
    ref = pd.read_csv(REPORTS_DIR / "conformal_metrics.csv")
    ref = ref[(ref.protocol == "readme_split") & (ref.alpha == ALPHA)]
    names = {"window": "window", "ref": "window + ref"}
    worst = 0.0
    for key, m in meta_models.items():
        tag = key.split("_")[1]
        for method in ("cycle", "cell"):
            r = ref[(ref.width == m["width_mah"]) & (ref.features == names[tag]) & (ref.method == method)].iloc[0]
            worst = max(worst, abs(r.q - m["q_hat"][method]), abs(r.coverage - m["test"]["coverage"][method]),
                        abs(r.mae - m["test"]["mae"]))
    print(f"Max abs difference to reports/conformal_metrics.csv: {worst:.2e}")
    if worst > 1e-5:
        raise SystemExit("Mismatch with Phase 3 results")


def sample_windows(g: Grid, preds, groups):
    """Raw first-400-mAh samples of SAMPLE_CELLS plus the training pipeline's predictions."""
    pos = g.meta.groupby("cell_id", sort=False).cumcount().to_numpy()
    cells = []
    for cid in SAMPLE_CELLS:
        rows = np.flatnonzero(groups == cid)
        rows = rows[np.argsort(pos[rows])]
        # cycles after the 10 reference cycles (their fingerprint is the full 10-cycle median),
        # evenly spaced over the cell's life
        later = rows[10:]
        pick = later[np.unique(np.round(np.linspace(0, len(later) - 1, SAMPLE_WINDOWS_PER_CELL)).astype(int))]
        with open(RAW_DIR / f"{cid}.pkl", "rb") as f:
            raw = pickle.load(f)
        data = raw[next(iter(raw))]["data"]

        def window(row):
            t, i, v, q, stage, _ = discharge_curve(data[g.meta.cycle[row]])
            n = int(np.searchsorted(q, SAMPLE_Q_MAX, side="left")) + 1   # first sample with q >= 400
            assert q[n - 1] >= SAMPLE_Q_MAX and (stage[:n] == 0).all()
            return {"time_s": (t[:n] - t[0]).tolist(), "current_ma": i[:n].tolist(),
                    "voltage_v": v[:n].tolist()}

        cells.append({
            "cell_id": cid,
            "reference_cycles": [int(g.meta.cycle[r]) for r in rows[:10]],
            "reference_windows": [window(r) for r in rows[:10]],
            "cycles": [int(g.meta.cycle[r]) for r in pick],
            "soh": [round(float(g.meta.soh[r]), 6) for r in pick],
            "windows": [window(r) for r in pick],
            "expected": {k: [float(p[r]) for r in pick] for k, p in preds.items()},
        })
    return {"description": "Raw samples of the first 400 mAh of discharge after a full charge for "
                           "README test cells of the HUST dataset (never used for training or calibration). "
                           "time_s from the start of discharge, current_ma as magnitude. 'expected' holds "
                           "the predictions of the training pipeline (generated by "
                           "experiments/train_window_models.py).",
            "cells": cells}


def main():
    np.random.seed(SEED)
    if not CACHE_PATH.exists():
        raise SystemExit("Run experiments/partial_window.py first to build the grid cache.")
    g = Grid.load(CACHE_PATH)
    y = g.meta.soh.to_numpy()
    groups = g.meta.cell_id.to_numpy()
    train_idx, test = cell_split(groups)
    fit, cal = split_train_cal(train_idx, groups, SEED)
    assert set(SAMPLE_CELLS) <= set(groups[test])

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("Training partial-window models ...")
    meta_models, preds = train_models(g, y, groups, fit, cal, test)
    check_against_phase3(meta_models)

    def cell_list(idx):
        return sorted(np.unique(groups[idx]).tolist(), key=lambda c: tuple(map(int, c.split("-"))))

    meta = {
        "created_by": "experiments/train_window_models.py",
        "created": date.today().isoformat(),
        "xgboost_version": xgb.__version__,
        "label": "SOH = discharge capacity / discharge capacity of the cell's first cycle",
        "window": "charge removed since the start of a discharge that follows a full charge, "
                  "[0, width_mah] mAh; current magnitude in mA",
        "nominal_coverage": 1 - ALPHA,
        "q_step_mah": 5.0,
        "n_ref_max": 10,
        "split": {"seed": SEED, "fit_cells": cell_list(fit), "calibration_cells": cell_list(cal),
                  "test_cells": cell_list(test)},
        "models": meta_models,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {MODEL_DIR / 'metadata.json'}")

    sample = sample_windows(g, preds, groups)
    SAMPLE_PATH.write_text(json.dumps(sample, separators=(",", ":")) + "\n")
    print(f"Wrote {SAMPLE_PATH} ({SAMPLE_PATH.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
