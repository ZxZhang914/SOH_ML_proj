"""
Feature extraction from battery discharge cycles.

SOH = dq[cycle] / dq[1]  (capacity-based, relative to first cycle)
"""

import numpy as np
import pandas as pd


def compute_soh(dq: dict) -> dict:
    """Return {cycle_num: SOH} using first cycle capacity as nominal."""
    q0 = dq[min(dq.keys())]
    return {cyc: q / q0 for cyc, q in dq.items()}


def extract_cycle_features(cycle_df: pd.DataFrame) -> dict:
    """
    Extract scalar features from one discharge cycle DataFrame.
    Columns expected: time, voltage, current, capacity (all numeric).
    """
    v = cycle_df["voltage"].values
    i = cycle_df["current"].values   # negative for discharge
    cap = cycle_df["capacity"].values
    t = cycle_df["time"].values

    features = {
        # Voltage statistics
        "v_mean": v.mean(),
        "v_std":  v.std(),
        "v_min":  v.min(),
        "v_max":  v.max(),
        # Current statistics (absolute)
        "i_mean": np.abs(i).mean(),
        # ICA proxy: largest |dQ/dV| peak
        "ica_peak": _ica_peak(v, cap),
        # Duration as proxy for internal resistance growth
        "cycle_duration_s": t[-1] - t[0] if len(t) > 1 else 0.0,
    }
    return features


def _ica_peak(voltage: np.ndarray, capacity: np.ndarray) -> float:
    dV = np.diff(voltage)
    dQ = np.diff(capacity)
    mask = np.abs(dV) > 1e-4
    if mask.sum() < 3:
        return np.nan
    return float(np.abs(dQ[mask] / dV[mask]).max())


def build_feature_matrix(cell: dict) -> pd.DataFrame:
    """
    Build a feature DataFrame for one cell.

    Args:
        cell: dict returned by hust_loader.load_cell, with keys 'dq', 'rul', 'cycles'

    Returns:
        DataFrame indexed by cycle number with feature columns + 'soh' + 'rul'
    """
    soh_map = compute_soh(cell["dq"])
    rul_map = cell.get("rul", {})

    rows = []
    for cyc_num in sorted(cell["cycles"].keys()):
        df = cell["cycles"][cyc_num]
        feats = extract_cycle_features(df)
        feats["cycle"] = cyc_num
        feats["soh"]   = soh_map.get(cyc_num, np.nan)
        feats["rul"]   = rul_map.get(cyc_num, np.nan)
        rows.append(feats)

    result = pd.DataFrame(rows).set_index("cycle")
    return result
