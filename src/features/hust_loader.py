"""
Load battery pkl files into a unified format.

Each .pkl file structure:
  { cell_id: { 'rul': {cycle: int}, 'dq': {cycle: float (mAh)}, 'data': {cycle: DataFrame} } }

DataFrame columns: Status, Cycle number, Current (mA), Voltage (V), Capacity (mAh), Time (s)
Discharge rows identified by Status containing 'discharge'.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd


def load_cell(pkl_path: str | Path) -> dict:
    """
    Load one pkl file and return a normalised cell dict with keys:
      - 'dq':   {cycle_num: discharge_capacity_mAh}
      - 'rul':  {cycle_num: rul_int}
      - 'cycles': {cycle_num: discharge_only DataFrame with renamed columns}
    """
    pkl_path = Path(pkl_path)
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)

    cell_id = list(raw.keys())[0]
    cell = raw[cell_id]

    cycles_out = {}
    for cyc_num, df in cell["data"].items():
        discharge = df[df["Status"].str.contains("discharge", case=False, na=False)].copy()
        if discharge.empty:
            continue
        discharge = discharge.rename(columns={
            "Time (s)":      "time",
            "Voltage (V)":   "voltage",
            "Current (mA)":  "current",
            "Capacity (mAh)": "capacity",
        })[["time", "voltage", "current", "capacity"]].reset_index(drop=True)
        cycles_out[cyc_num] = discharge

    return {
        "dq":     cell["dq"],
        "rul":    cell.get("rul", {}),
        "cycles": cycles_out,
    }


def load_dataset(raw_dir: str | Path) -> dict[str, dict]:
    """
    Load all .pkl files under raw_dir (searches one level deep for subdirs too).

    Returns:
        dict mapping cell_id -> cell dict (see load_cell)
    """
    raw_dir = Path(raw_dir)
    pkl_files = list(raw_dir.glob("*.pkl")) + list(raw_dir.glob("**/*.pkl"))
    pkl_files = sorted(set(pkl_files))

    dataset = {}
    for pkl_file in pkl_files:
        cell_id = pkl_file.stem
        try:
            dataset[cell_id] = load_cell(pkl_file)
            n = len(dataset[cell_id]["cycles"])
            print(f"  {cell_id}: {n} discharge cycles")
        except Exception as e:
            print(f"  Warning: failed to load {pkl_file.name}: {e}")

    print(f"\nLoaded {len(dataset)} cells total.")
    return dataset
