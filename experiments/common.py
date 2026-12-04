"""
Shared helpers for the experiment scripts in this folder.

Everything here mirrors the setup used in notebooks/02_modeling.ipynb so that
results stay comparable with the README numbers:
  * cell-level GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
  * XGBoost hyperparameters from the notebook
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RAW_DIR = ROOT / "data" / "raw" / "our_data"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

SEED = 42

# Feature set used by the deployed model (notebooks/02_modeling.ipynb, api/main.py)
FEATURE_COLS = ["v_mean", "v_std", "v_min", "v_max",
                "i_mean", "ica_peak", "cycle_duration_s"]

# Hyperparameters from notebooks/02_modeling.ipynb. The notebook additionally used
# early_stopping_rounds=30 with the *test* set as eval_set; we train for the fixed
# 500 rounds instead so the test cells are never used for model selection.
XGB_PARAMS = dict(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=SEED,
    tree_method="hist",
    # Results do not depend on this; the default (all cores) oversubscribes badly on WSL
    # (~290 s vs ~20 s per fit here).
    n_jobs=8,
)


def list_cell_files(raw_dir: Path = RAW_DIR) -> list[Path]:
    """Same discovery and ordering as src.features.hust_loader.load_dataset."""
    files = list(raw_dir.glob("*.pkl")) + list(raw_dir.glob("**/*.pkl"))
    return sorted(set(files))


def cell_split(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row indices (train, test) of the README split.

    GroupShuffleSplit permutes np.unique(groups), so the split depends only on the
    set of cell ids, not on row order.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(gss.split(np.zeros(len(groups)), groups=groups))
    return train_idx, test_idx


def group_kfold(groups: np.ndarray, n_splits: int = 5):
    """Deterministic GroupKFold over cells (sklearn default: no shuffling)."""
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), groups=groups))


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
    }


def per_cell_mae(df: pd.DataFrame, y_col: str, pred_col: str,
                 group_col: str = "cell_id") -> pd.Series:
    err = (df[pred_col] - df[y_col]).abs()
    return err.groupby(df[group_col]).mean()


def fmt_pm(values, digits: int = 4) -> str:
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.{digits}f} ± {values.std(ddof=1):.{digits}f}"


def df_to_markdown(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    """Minimal markdown table writer (avoids the optional `tabulate` dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    def fmt(v, is_float):
        if is_float:
            return "" if np.isnan(v) else format(v, floatfmt)
        return str(v)

    # format column by column: iterrows() would upcast integer columns to float
    columns = [[fmt(v, pd.api.types.is_float_dtype(df[c])) for v in df[c]] for c in cols]
    for cells in zip(*columns):
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
