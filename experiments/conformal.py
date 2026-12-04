"""
Phase 3 - uncertainty for partial-window SOH with split conformal prediction.

Models: XGBoost on windows that start at full charge (Phase 2 main setting), widths
100 / 200 / 400 mAh, with window features only and with the commissioning fingerprint.

Group-aware split conformal: test cells = README test cells; calibration cells are drawn
from the README training cells (25 % of them, GroupShuffleSplit), so training, calibration
and test cells are disjoint. Two calibrations of the same model:

  * cycle-level (standard): score = |y - y_hat| on every calibration cycle; q = the
    ceil((n+1)(1-alpha))/n empirical quantile. Targets marginal coverage over cycles.
  * cell-level: each calibration cell contributes one score, the (1-alpha) quantile of its
    own |y - y_hat|; q = the conformal quantile of these per-cell scores. Treating cells
    as the exchangeable units, a new cell then has per-cell coverage >= 1-alpha with
    probability >= 1-alpha.

Reported at 90 % nominal (80 % and 95 % in the CSV): coverage on the test cells, mean
interval width, per-cell coverage, plus GroupKFold(5) and 10 different calibration draws.

Usage (from the repo root; needs the grid cache from partial_window.py):
    python experiments/conformal.py

Outputs:
    reports/conformal.md
    reports/conformal_metrics.csv
    reports/figures/conformal_intervals.png
"""

from __future__ import annotations

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402

from common import (FIGURES_DIR, REPORTS_DIR, SEED, XGB_PARAMS, cell_split,  # noqa: E402
                    df_to_markdown, group_kfold)
from partial_window import (C_GRID, C_MUTED, C_SERIES, C_TEXT, CACHE_PATH, NOMINAL_MAH,  # noqa: E402
                            Grid, _style, add_reference, window_features)

WIDTHS = [100, 200, 400]
FEATURE_SETS = ["window", "window + ref"]
ALPHAS = [0.2, 0.1, 0.05]          # 80 / 90 / 95 % nominal
MAIN_ALPHA = 0.1
CAL_FRACTION = 0.25
N_CAL_DRAWS = 10


def conformal_q(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else float(np.sort(scores)[k - 1])


def calibrate(resid_cal: np.ndarray, groups_cal: np.ndarray, alpha: float) -> dict[str, float]:
    per_cell = pd.Series(resid_cal).groupby(groups_cal).quantile(1 - alpha, interpolation="higher")
    return {"cycle": conformal_q(resid_cal, alpha), "cell": conformal_q(per_cell.to_numpy(), alpha)}


def split_train_cal(train_idx: np.ndarray, groups: np.ndarray, seed: int):
    gss = GroupShuffleSplit(n_splits=1, test_size=CAL_FRACTION, random_state=seed)
    fit, cal = next(gss.split(train_idx, groups=groups[train_idx]))
    return train_idx[fit], train_idx[cal]


def run_once(X, y, groups, fit_idx, cal_idx, test_idx):
    """Train on fit cells, calibrate on cal cells, evaluate on test cells."""
    model = xgb.XGBRegressor(**XGB_PARAMS).fit(X[fit_idx], y[fit_idx])
    resid_cal = np.abs(y[cal_idx] - model.predict(X[cal_idx]))
    pred = model.predict(X[test_idx])
    resid = np.abs(y[test_idx] - pred)
    out = []
    for alpha in ALPHAS:
        for method, q in calibrate(resid_cal, groups[cal_idx], alpha).items():
            covered = resid <= q
            cell_cov = pd.Series(covered).groupby(groups[test_idx]).mean()
            out.append({"alpha": alpha, "method": method, "q": q, "int_width": 2 * q,
                        "coverage": covered.mean(), "cell_cov_min": cell_cov.min(),
                        "cell_cov_median": cell_cov.median(),
                        "frac_cells_cov_ge_nominal": (cell_cov >= 1 - alpha).mean(),
                        "mae": resid.mean()})
    return out, pred, resid, model


def features_for(g: Grid, width: int, feats: str) -> np.ndarray:
    X = window_features(g, 0.0, float(width))
    if feats == "window + ref":
        X = add_reference(g, X)
    return X.to_numpy(dtype=float)


def main():
    np.random.seed(SEED)
    if not CACHE_PATH.exists():
        raise SystemExit("Run experiments/partial_window.py first to build the grid cache.")
    g = Grid.load(CACHE_PATH)
    y = g.meta.soh.to_numpy()
    groups = g.meta.cell_id.to_numpy()
    train_idx, test_idx = cell_split(groups)
    folds = group_kfold(groups, 5)

    rows, per_cell_rows, example = [], [], None
    t0 = time.time()
    for width in WIDTHS:
        for feats in FEATURE_SETS:
            X = features_for(g, width, feats)
            head = {"width": width, "features": feats}
            # README split, main calibration draw
            fit, cal = split_train_cal(train_idx, groups, SEED)
            res, pred, resid, _ = run_once(X, y, groups, fit, cal, test_idx)
            rows += [{**head, "protocol": "readme_split", "draw": SEED, "n_fit_cells": len(np.unique(groups[fit])),
                      "n_cal_cells": len(np.unique(groups[cal])), **r} for r in res]
            if width == 200 and feats == "window + ref":
                example = (pred, resid, rows[-len(res):])
            # README split, other calibration draws
            for draw in range(N_CAL_DRAWS):
                fit_d, cal_d = split_train_cal(train_idx, groups, draw)
                res_d, *_ = run_once(X, y, groups, fit_d, cal_d, test_idx)
                rows += [{**head, "protocol": "readme_split_draws", "draw": draw, **r} for r in res_d]
            # GroupKFold(5): each fold's test cells; calibration cells from the other folds
            for k, (tr, te) in enumerate(folds):
                fit_k, cal_k = split_train_cal(tr, groups, SEED)
                res_k, pred_k, resid_k, _ = run_once(X, y, groups, fit_k, cal_k, te)
                rows += [{**head, "protocol": "gkf", "draw": k, **r} for r in res_k]
                # per-cell coverage at 90 % for the per-cell figure / table
                for r in res_k:
                    if r["alpha"] != MAIN_ALPHA:
                        continue
                    cov = pd.Series(resid_k <= r["q"]).groupby(groups[te]).mean()
                    per_cell_rows += [{**head, "method": r["method"], "cell_id": c, "coverage": v}
                                      for c, v in cov.items()]
            print(f"  W={width:3d} {feats:12s} done ({time.time() - t0:.0f}s)", flush=True)

    res = pd.DataFrame(rows)
    per_cell = pd.DataFrame(per_cell_rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(REPORTS_DIR / "conformal_metrics.csv", index=False, float_format="%.6f")
    fig_intervals(g, y, groups, test_idx, example, per_cell, FIGURES_DIR / "conformal_intervals.png")
    write_report(res, per_cell, groups, train_idx, test_idx, REPORTS_DIR / "conformal.md")
    print(f"Wrote {REPORTS_DIR / 'conformal.md'}")


# ─────────────────────────────────────────────────────────────────────────────

def fig_intervals(g, y, groups, test_idx, example, per_cell, path):
    pred, resid, res = example
    q = {r["method"]: r["q"] for r in res if r["alpha"] == MAIN_ALPHA}
    cells = pd.Series(resid).groupby(groups[test_idx]).mean().sort_values()
    cid = cells.index[len(cells) // 2]                     # median-error test cell
    m = groups[test_idx] == cid
    cyc = g.meta.cycle.to_numpy()[test_idx][m]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    ax.fill_between(cyc, pred[m] - q["cell"], pred[m] + q["cell"], color=C_SERIES[0], alpha=0.12, lw=0,
                    label=f"90 % interval, cell-level (±{q['cell']:.3f})")
    ax.fill_between(cyc, pred[m] - q["cycle"], pred[m] + q["cycle"], color=C_SERIES[0], alpha=0.25, lw=0,
                    label=f"90 % interval, cycle-level (±{q['cycle']:.3f})")
    ax.plot(cyc, pred[m], color=C_SERIES[0], lw=1.2, label="predicted SOH")
    ax.plot(cyc, y[test_idx][m], color=C_TEXT, lw=1.5, label="true SOH")
    ax.set_title(f"Test cell {cid}: 200 mAh window from full charge + fingerprint", color=C_TEXT, loc="left")
    ax.set_xlabel("Cycle", color=C_TEXT)
    ax.set_ylabel("SOH", color=C_TEXT)
    _style(ax)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=C_TEXT, loc="lower left")

    ax = axes[1]
    d = per_cell[(per_cell.width == 200) & (per_cell.features == "window + ref")]
    order = d[d.method == "cycle"].sort_values("coverage").cell_id.tolist()
    xpos = {c: i for i, c in enumerate(order)}
    for method, color, label in [("cycle", C_SERIES[0], "cycle-level"), ("cell", C_SERIES[1], "cell-level")]:
        dm = d[d.method == method]
        ax.scatter([xpos[c] for c in dm.cell_id], dm.coverage, s=22, color=color, label=label,
                   edgecolor="white", linewidth=0.8, zorder=3)
    ax.axhline(0.9, color=C_MUTED, ls="--", lw=1)
    ax.text(0, 0.9, " 90 % nominal", va="bottom", color=C_MUTED, fontsize=8.5)
    ax.set_xticks([])
    ax.set_xlabel("77 cells (out-of-fold, GroupKFold(5)), sorted by cycle-level coverage", color=C_TEXT)
    ax.set_ylabel("Coverage within the cell", color=C_TEXT)
    ax.set_title("Per-cell coverage, 200 mAh + fingerprint", color=C_TEXT, loc="left")
    ax.set_ylim(-0.02, 1.05)
    _style(ax)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=C_TEXT, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_report(res, per_cell, groups, train_idx, test_idx, path):
    main = res[(res.protocol == "readme_split") & (res.alpha == MAIN_ALPHA)]
    draws = res[(res.protocol == "readme_split_draws") & (res.alpha == MAIN_ALPHA)]
    gkf = res[(res.protocol == "gkf") & (res.alpha == MAIN_ALPHA)]
    n_fit = int(main.n_fit_cells.iloc[0])
    n_cal = int(main.n_cal_cells.iloc[0])

    def pm(s):
        return f"{s.mean():.3f} ± {s.std(ddof=1):.3f}"

    rows = []
    for (w, f, mth), d in main.groupby(["width", "features", "method"], sort=False):
        dd = draws[(draws.width == w) & (draws.features == f) & (draws.method == mth)]
        dg = gkf[(gkf.width == w) & (gkf.features == f) & (gkf.method == mth)]
        pc = per_cell[(per_cell.width == w) & (per_cell.features == f) & (per_cell.method == mth)].coverage
        r = d.iloc[0]
        rows.append({
            "Width (mAh)": int(w), "Features": f, "Calibration": f"{mth}-level",
            "Test coverage": f"{r.coverage:.3f}", "Mean width": f"{r.int_width:.4f}",
            "Test cells covered >= 90 %": f"{r.frac_cells_cov_ge_nominal:.0%}",
            "Worst test cell": f"{r.cell_cov_min:.3f}",
            f"Coverage, {N_CAL_DRAWS} cal. draws": pm(dd.coverage),
            f"Width, {N_CAL_DRAWS} cal. draws": f"{dd.int_width.mean():.4f} ± {dd.int_width.std(ddof=1):.4f}",
            "GKF(5) coverage": pm(dg.coverage),
            "GKF(5) width": f"{dg.int_width.mean():.4f} ± {dg.int_width.std(ddof=1):.4f}",
            "77 cells covered >= 90 % (OOF)": f"{(pc >= 0.9).mean():.0%}",
        })
    tbl = pd.DataFrame(rows)

    nom = res[(res.protocol == "readme_split")].pivot_table(
        index=["width", "features", "method"], columns="alpha", values=["coverage", "int_width"], sort=False)
    nom_rows = []
    for (w, f, mth), r in nom.iterrows():
        nom_rows.append({"Width (mAh)": int(w), "Features": f, "Calibration": f"{mth}-level",
                         **{f"Coverage @{1 - a:.0%}": f"{r[('coverage', a)]:.3f}" for a in ALPHAS},
                         **{f"Width @{1 - a:.0%}": f"{r[('int_width', a)]:.4f}" for a in ALPHAS}})

    head = main[(main.width == 200) & (main.features == "window + ref")].set_index("method")
    head_w = main[(main.width == 200) & (main.features == "window")].set_index("method")
    pc200 = per_cell[(per_cell.width == 200) & (per_cell.features == "window + ref")]
    pc_cycle = pc200[pc200.method == "cycle"].coverage
    pc_cell = pc200[pc200.method == "cell"].coverage
    g200 = gkf[(gkf.width == 200) & (gkf.features == "window + ref")].set_index("method")
    cyc_main = main[main.method == "cycle"]
    cyc_gkf = gkf[gkf.method == "cycle"].groupby(["width", "features"]).coverage.mean()
    low = cyc_main.loc[cyc_main.coverage.idxmin()]
    inf95 = res[(res.protocol == "readme_split") & (res.alpha == 0.05) & (res.method == "cell")]
    need = int(np.ceil(1 / 0.05 - 1))

    L = ["# Phase 3 - Conformal intervals for partial-window SOH", "",
         "Generated by `python experiments/conformal.py` (seed 42). Every number below comes from that run.", "",
         "## Setup", "",
         "- Models: XGBoost (notebook hyperparameters) on windows starting at full charge, widths "
         f"{WIDTHS} mAh, window features only or with the commissioning fingerprint (Phase 2).",
         f"- Cells: README test cells ({len(np.unique(groups[test_idx]))}) for testing; the "
         f"{len(np.unique(groups[train_idx]))} README training cells are split by cell into {n_fit} for "
         f"fitting and {n_cal} for calibration (GroupShuffleSplit, {CAL_FRACTION:.0%}, random_state=42). "
         "Training, calibration and test cells are disjoint.",
         "- Cycle-level calibration: standard split conformal on |y - y_hat| over all calibration cycles. "
         "Cell-level calibration: one score per calibration cell (its own 90 % quantile of |y - y_hat|), "
         "conformal quantile over cells; it targets coverage *within* each new cell rather than on average.",
         f"- Robustness: the same evaluation for {N_CAL_DRAWS} different calibration-cell draws (random_state "
         "0-9), and GroupKFold(5) over all 77 cells (calibration cells drawn from each fold's training cells). "
         "Per-cell coverage over 77 cells uses each cell's out-of-fold GroupKFold prediction.", "",
         "## Results at 90 % nominal coverage", "",
         df_to_markdown(tbl), "",
         "![Conformal intervals](figures/conformal_intervals.png)", "",
         "Coverage and width at 80 / 90 / 95 % nominal (README split, main calibration draw):", "",
         df_to_markdown(pd.DataFrame(nom_rows)), "",
         "## Findings", "",
         f"- **Average coverage is close to nominal, but depends on the calibration cells.** Cycle-level "
         f"calibration gives {cyc_main.coverage.min():.3f}-{cyc_main.coverage.max():.3f} test coverage across the six "
         f"models (lowest: {int(low.width)} mAh, {low.features}) and {cyc_gkf.min():.3f}-{cyc_gkf.max():.3f} as "
         f"GroupKFold(5) mean. For the 200 mAh window from full charge with the fingerprint, "
         f"cycle-level calibration gives {head.loc['cycle', 'coverage']:.1%} coverage on the test cells at 90 % "
         f"nominal with a mean interval width of {head.loc['cycle', 'int_width']:.4f} SOH "
         f"(±{head.loc['cycle', 'q']:.4f}); over {N_CAL_DRAWS} different calibration-cell draws "
         f"{pm(draws[(draws.width == 200) & (draws.features == 'window + ref') & (draws.method == 'cycle')].coverage)}, "
         f"and GroupKFold(5) {pm(g200.loc['cycle', 'coverage'])}. Without the fingerprint the interval is "
         f"{head_w.loc['cycle', 'int_width']:.4f} wide.",
         f"- **Per-cell coverage does not hold with cycle-level calibration.** Errors are dominated by a "
         f"per-cell offset, so some cells are covered almost everywhere and others hardly at all: over the "
         f"77 cells (out-of-fold), only {(pc_cycle >= 0.9).mean():.0%} reach 90 % coverage, the median cell "
         f"{pc_cycle.median():.3f} and the worst {pc_cycle.min():.3f}.",
         f"- **Cell-level calibration buys per-cell coverage with width.** It widens the interval to "
         f"{head.loc['cell', 'int_width']:.4f} (test coverage {head.loc['cell', 'coverage']:.1%}); then "
         f"{(pc_cell >= 0.9).mean():.0%} of the 77 cells are covered at >= 90 % (worst cell {pc_cell.min():.3f}).",
         "", "## Caveats", "",
         "- Cycles within a cell are strongly dependent, so the cycle-level guarantee is only approximate; "
         "cells are the natural exchangeable unit, which is what the cell-level variant uses. With "
         f"{n_cal} calibration cells, the cell-level quantile is a high order statistic over few cells "
         "and moves noticeably between calibration draws.",
         f"- With {n_cal} calibration cells the cell-level quantile at 95 % nominal is infinite "
         f"(ceil((n+1)(1-alpha)) > n; it needs at least {need} calibration cells), as the 80/90/95 % table shows "
         f"({int(np.isinf(inf95.q).sum())} of {len(inf95)} models).",
         "- Intervals are constant-width (absolute-residual score). A normalised score would let the "
         "width adapt per prediction; not done here.", ""]
    path.write_text("\n".join(L))


if __name__ == "__main__":
    main()
