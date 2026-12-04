"""
Battery SOH Prediction & Explainability Dashboard
Run: streamlit run app/dashboard.py

Two tabs:
  * Partial window: SOH + 90 % conformal interval from the first 100-400 mAh of a
    discharge (POST /predict_window)
  * Full-discharge model (deprecated): the original model and its SHAP view
    (POST /predict, /explain)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import os

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go

# ── Constants ─────────────────────────────────────────────────────────────────
API_URL     = os.environ.get("SOH_API_URL", "http://127.0.0.1:8000")
SAMPLE_PATH = Path(__file__).parent / "sample_data.csv"
WINDOW_SAMPLE_PATH = Path(__file__).parent / "sample_windows.json"

# Chart colors (blue = prediction, near-black = measured, gray = reference lines)
C_PRED, C_TRUE, C_MUTED = "#257de0", "#191919", "#666666"

FEATURE_COLS = [
    "v_mean", "v_std", "v_min", "v_max",
    "i_mean", "ica_peak", "cycle_duration_s",
]
FEATURE_LABELS = {
    "v_mean":  "Mean Voltage (V)",
    "v_std":   "Voltage Std Dev",
    "v_min":   "Min Voltage (V)",
    "v_max":   "Max Voltage (V)",
    "i_mean":  "Mean Current (mA)",
    "ica_peak": "ICA Peak (dQ/dV)",
    "cycle_duration_s": "Cycle Duration (s)",
}


# ── API client ────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def api_post(endpoint: str, records: list[dict]) -> dict:
    resp = requests.post(f"{API_URL}/{endpoint}", json={"cycles": records}, timeout=120)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(show_spinner=False)
def api_get(endpoint: str) -> dict | None:
    try:
        resp = requests.get(f"{API_URL}/{endpoint}", timeout=30)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return None


@st.cache_data(show_spinner=False)
def api_post_json(endpoint: str, payload_json: str) -> dict:
    resp = requests.post(f"{API_URL}/{endpoint}", data=payload_json,
                         headers={"Content-Type": "application/json"}, timeout=120)
    resp.raise_for_status()
    return resp.json()


def call_api(endpoint: str, features: pd.DataFrame | None = None, payload: dict | None = None) -> dict:
    try:
        if payload is not None:
            return api_post_json(endpoint, json.dumps(payload))
        return api_post(endpoint, features.to_dict("records"))
    except requests.ConnectionError:
        st.error(
            f"Cannot reach the SOH API at `{API_URL}` — "
            "start it with `uvicorn api.main:app --port 8000`."
        )
        st.stop()
    except requests.HTTPError as e:
        detail = e.response.json().get("detail", e.response.text[:300])
        st.error(f"API error {e.response.status_code}: {detail}")
        st.stop()


# ── Plots ─────────────────────────────────────────────────────────────────────
def soh_curve(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if "soh" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["soh"],
            mode="lines", name="Actual SOH",
            line=dict(color="#1f77b4", width=1.5),
        ))
    fig.add_trace(go.Scatter(
        x=df.index, y=df["soh_pred"],
        mode="lines", name="Predicted SOH",
        line=dict(color="#ff7f0e", dash="dash", width=1.5),
    ))
    fig.add_hline(y=0.8, line_dash="dot", line_color="red",
                  annotation_text="EOL (80%)", annotation_position="bottom right")
    fig.update_layout(
        title="SOH Degradation Curve",
        xaxis_title="Cycle",
        yaxis_title="SOH",
        yaxis_range=[max(0.5, df["soh_pred"].min() - 0.05), 1.05],
        legend=dict(x=0.75, y=0.95),
        height=360,
    )
    return fig


def feature_trend(df: pd.DataFrame, col: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df[col],
        mode="lines", line=dict(width=1.2),
    ))
    fig.update_layout(
        title=FEATURE_LABELS.get(col, col),
        xaxis_title="Cycle",
        yaxis_title=FEATURE_LABELS.get(col, col),
        height=260,
        margin=dict(t=40, b=30),
    )
    return fig


def interval_curve(cycles, pred: dict, soh=None) -> go.Figure:
    lower = [p["lower"] for p in pred["predictions"]]
    upper = [p["upper"] for p in pred["predictions"]]
    est = [p["soh"] for p in pred["predictions"]]
    nominal = f"{pred['nominal_coverage']:.0%}"
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cycles, y=upper, mode="lines", line=dict(width=0),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=cycles, y=lower, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(37,125,224,0.18)", name=f"{nominal} interval",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=cycles, y=est, mode="lines+markers", name="Predicted SOH",
                             line=dict(color=C_PRED, width=2), marker=dict(size=6),
                             customdata=np.c_[lower, upper],
                             hovertemplate="cycle %{x}<br>predicted %{y:.3f}"
                                           "<br>interval %{customdata[0]:.3f}-%{customdata[1]:.3f}<extra></extra>"))
    if soh is not None:
        fig.add_trace(go.Scatter(x=cycles, y=soh, mode="lines", name="Measured SOH",
                                 line=dict(color=C_TRUE, width=2),
                                 hovertemplate="cycle %{x}<br>measured %{y:.3f}<extra></extra>"))
    fig.add_hline(y=0.8, line_dash="dot", line_color=C_MUTED,
                  annotation_text="EOL (80 %)", annotation_position="bottom right")
    lo = min(lower + ([min(soh)] if soh is not None else []))
    fig.update_layout(title="SOH from partial discharge windows", xaxis_title="Cycle", yaxis_title="SOH",
                      yaxis_range=[max(0.5, lo - 0.03), 1.08], height=380, hovermode="closest",
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"))
    return fig


def _charge_mah(w: dict) -> np.ndarray:
    t, i = np.asarray(w["time_s"], float), np.abs(np.asarray(w["current_ma"], float))
    return np.r_[0.0, np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(t))] / 3600.0


def window_curves(curves: list[tuple[str, dict, str]], width: int | None) -> go.Figure:
    fig = go.Figure()
    for name, w, color in curves:
        fig.add_trace(go.Scatter(x=_charge_mah(w), y=w["voltage_v"], mode="lines", name=name,
                                 line=dict(color=color, width=2),
                                 hovertemplate="%{x:.0f} mAh<br>%{y:.3f} V<extra></extra>"))
    if width is not None:
        fig.add_vrect(x0=0, x1=width, fillcolor="rgba(37,125,224,0.08)", line_width=0,
                      annotation_text=f"model window 0-{width} mAh", annotation_position="top left")
    fig.update_layout(title="What the model sees: voltage vs charge removed", xaxis_title="Charge removed (mAh)",
                      yaxis_title="Voltage (V)", height=320, margin=dict(t=50, b=40),
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"))
    return fig


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Battery SOH Dashboard",
    page_icon="🔋",
    layout="wide",
)

st.title("🔋 Battery State of Health Dashboard")
st.caption("SOH of lithium-ion cells (HUST dataset) from a partial discharge, with a conformal "
           "prediction interval, plus the original full-discharge model for comparison.")

def render_full_discharge_tab():
    # ── Data source ──────────────────────────────────────────────────────────────
    st.warning(
        "**Deprecated.** This model uses mean current and duration over the *full* discharge, from "
        "which the label can be recomputed without any model (see *Leakage audit* in the README). "
        "Its accuracy and SHAP ranking reflect that leakage, not battery physics."
    )
    src_col, up_col = st.columns([1, 2])
    with src_col:
        if st.button("⚡ Load sample data", use_container_width=True,
                     help="Load 5 pre-computed cells from the HUST dataset"):
            st.session_state["df_raw"] = pd.read_csv(SAMPLE_PATH)

    with up_col:
        uploaded = st.file_uploader(
            "Upload your own CSV",
            type="csv",
            help=f"Required columns: {', '.join(FEATURE_COLS)}",
        )
        if uploaded is not None:
            st.session_state["df_raw"] = pd.read_csv(uploaded)

    with src_col:
        with open(SAMPLE_PATH, "rb") as f:
            st.download_button("⬇ Download sample CSV", f, file_name="sample_data.csv",
                               mime="text/csv", use_container_width=True)

    # ── Load data from session state ─────────────────────────────────────────────
    if "df_raw" not in st.session_state:
        st.info("Click **⚡ Load sample data** or upload your own CSV.")
        return

    df_raw = st.session_state["df_raw"]
    missing = [c for c in FEATURE_COLS if c not in df_raw.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
        return

    # ── Cell selector (if multi-cell file) ───────────────────────────────────────
    if "cell_id" in df_raw.columns:
        cell_ids = sorted(df_raw["cell_id"].unique())
        selected_cell = st.selectbox("Select cell", cell_ids, key="full_cell")
        df = df_raw[df_raw["cell_id"] == selected_cell].reset_index(drop=True)
    else:
        df = df_raw.reset_index(drop=True)

    # ── Predict (via API) ─────────────────────────────────────────────────────────
    pred = call_api("predict", df[FEATURE_COLS])
    df["soh_pred"] = pred["soh_pred"]
    X = df[FEATURE_COLS].values

    # ── Top metrics ───────────────────────────────────────────────────────────────
    has_actual = "soh" in df.columns and df["soh"].notna().any()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Cycles",         f"{len(df):,}")
    col2.metric("Predicted SOH (last cycle)", f"{df['soh_pred'].iloc[-1]:.3f}")

    if has_actual:
        from sklearn.metrics import mean_absolute_error, root_mean_squared_error
        mae  = mean_absolute_error(df["soh"], df["soh_pred"])
        rmse = root_mean_squared_error(df["soh"], df["soh_pred"])
        col3.metric("MAE",  f"{mae:.4f}")
        col4.metric("RMSE", f"{rmse:.4f}")

    # EOL estimate
    if pred["eol_cycle"] is not None:
        st.info(f"Estimated EOL (SOH ≤ 80%): **cycle {pred['eol_cycle']}**")

    # ── SOH curve ─────────────────────────────────────────────────────────────────
    st.plotly_chart(soh_curve(df), use_container_width=True)

    # ── SHAP ─────────────────────────────────────────────────────────────────────
    st.subheader("SHAP Explanations")

    explanation = call_api("explain", df[FEATURE_COLS])
    shap_values = np.array(explanation["shap_values"])
    base_value  = explanation["base_value"]

    tab1, tab2 = st.tabs(["Feature importance", "Single-cycle waterfall"])

    with tab1:
        importance = np.abs(shap_values).mean(axis=0)
        order = np.argsort(importance)
        fig1 = go.Figure(go.Bar(
            x=importance[order],
            y=np.array(FEATURE_COLS)[order],
            orientation="h",
        ))
        fig1.update_layout(
            xaxis_title="Mean |SHAP value|",
            yaxis_title="Feature",
            height=400,
            margin=dict(t=20, b=40),
        )
        st.plotly_chart(fig1, use_container_width=True)

    with tab2:
        cycle_idx = st.slider("Cycle index", 0, len(df) - 1, min(50, len(df) - 1), key="full_cycle")
        cycle_shap = shap_values[cycle_idx]
        fig2 = go.Figure(go.Waterfall(
            orientation="h",
            measure=["absolute"] + ["relative"] * len(FEATURE_COLS),
            y=["Base value"] + FEATURE_COLS,
            x=[base_value] + cycle_shap.tolist(),
            text=[f"{base_value:.3f}"] + [f"{v:+.3f}" for v in cycle_shap],
            connector={"line": {"color": "#888"}},
        ))
        fig2.update_layout(
            title=f"Prediction: {base_value + cycle_shap.sum():.3f}",
            xaxis_title="Model output (SOH)",
            height=480,
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Feature trends ────────────────────────────────────────────────────────────
    st.subheader("Feature Trends")
    feat_choice = st.selectbox(
        "Feature to plot", key="full_feature", options=
        FEATURE_COLS,
        format_func=lambda c: FEATURE_LABELS.get(c, c),
    )
    st.plotly_chart(feature_trend(df, feat_choice), use_container_width=True)

    # ── Raw data ──────────────────────────────────────────────────────────────────
    with st.expander("Raw data"):
        st.dataframe(df, use_container_width=True)


# ── Partial-window tab ────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_window_sample() -> dict:
    return json.loads(WINDOW_SAMPLE_PATH.read_text())


def _cell_label(cell: dict) -> str:
    i_mean = np.mean(np.abs(cell["windows"][0]["current_ma"])) / 1000
    return f"Cell {cell['cell_id']} (discharge at {i_mean:.1f} A)"


def render_window_tab():
    st.markdown(
        "Estimates SOH from **only the first 100-400 mAh of a discharge that follows a full charge** "
        "(9-36 % of the 1.1 Ah nominal capacity), with a **90 % split-conformal prediction interval**. "
        "The optional *commissioning fingerprint* adds each feature's change since the cell's first "
        "10 cycles, which lowers the error for the same window (test metrics of the selected model "
        "are below the charts)."
    )

    source = st.radio("Data", ["Sample test cells", "Upload JSON"], horizontal=True,
                      label_visibility="collapsed", key="win_source")
    soh, cycles = None, None
    if source == "Sample test cells":
        sample = load_window_sample()
        cells = sample["cells"]
        idx = st.selectbox("Cell", range(len(cells)), format_func=lambda k: _cell_label(cells[k]),
                           key="win_cell",
                           help="README test cells: never used for training or calibration.")
        cell = cells[idx]
        windows, refs = cell["windows"], cell["reference_windows"]
        soh, cycles = cell["soh"], cell["cycles"]
    else:
        up = st.file_uploader(
            "Request JSON", type="json", key="win_upload",
            help="Same format as the POST /predict_window body: {\"windows\": [{\"time_s\": [...], "
                 "\"current_ma\": [...], \"voltage_v\": [...]}, ...], \"reference_windows\": [...]}. "
                 "Optional: \"cycles\" and \"soh\" lists for the x-axis and measured SOH.")
        if up is None:
            st.info("Upload a JSON file, or pick *Sample test cells*.")
            return
        data = json.load(up)
        windows, refs = data.get("windows", []), data.get("reference_windows", [])
        cycles = data.get("cycles") or list(range(1, len(windows) + 1))
        soh = data.get("soh")

    c1, c2, c3 = st.columns(3)
    width = c1.selectbox("Window (mAh from full charge)", ["auto", 100, 200, 400], index=2, key="win_width",
                         help="'auto' uses the widest model each window covers.")
    use_ref = c2.toggle("Commissioning fingerprint", value=bool(refs), disabled=not refs, key="win_ref",
                        help="Uses the same window from the cell's first 10 cycles.")
    calib = c3.radio("Interval calibration", ["cycle", "cell"], horizontal=True, key="win_cal",
                     format_func=lambda m: {"cycle": "per cycle (narrower)", "cell": "per cell (wider)"}[m],
                     help="Per cycle: 90 % coverage on average over cycles. Per cell: targets 90 % "
                          "coverage within each cell.")

    payload = {"windows": windows, "reference_windows": refs if use_ref else [],
               "width_mah": width, "calibration": calib}
    pred = call_api("predict_window", payload=payload)
    preds = pred["predictions"]
    est = np.array([p["soh"] for p in preds])
    half = np.array([(p["upper"] - p["lower"]) / 2 for p in preds])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Windows", f"{len(preds)}")
    m2.metric("Latest SOH", f"{est[-1]:.3f} ± {half[-1]:.3f}")
    if soh is not None:
        y = np.asarray(soh, float)
        m3.metric("MAE on this cell", f"{np.mean(np.abs(est - y)):.4f}")
        cov = np.mean((y >= [p["lower"] for p in preds]) & (y <= [p["upper"] for p in preds]))
        m4.metric("Interval covers measured SOH", f"{cov:.0%} of windows")
    else:
        m3.metric("Interval width", f"{2 * half.mean():.3f}")

    notes = sorted({w for p in preds for w in p["warnings"]} | set(pred["warnings"]))
    for note in notes:
        st.warning(note)

    st.plotly_chart(interval_curve(cycles, pred, soh), use_container_width=True)

    used = sorted({p["width_mah"] for p in preds})
    curves = [(f"Cycle {cycles[0]}", windows[0], "#84b9f3"), (f"Cycle {cycles[-1]}", windows[-1], C_PRED)]
    if use_ref:
        curves.insert(0, ("First reference cycle", refs[0], C_MUTED))
    st.plotly_chart(window_curves(curves, used[-1] if len(used) == 1 else None), use_container_width=True)

    info = api_get("model_info")
    if info is not None:
        key = f"w{used[-1]}_{'ref' if use_ref else 'window'}"
        m = info["models"][key]
        lo, hi = (x / 1000 for x in m["train_range"]["i_mean_ma"])
        st.caption(
            f"Model in use ({used[-1]} mAh window{' + fingerprint' if use_ref else ''}), tested on "
            f"{info['n_cells']['test_cells']} held-out cells: MAE {m['test']['mae']:.4f}, "
            f"{info['nominal_coverage']:.0%} interval covers {m['test']['coverage'][calib]:.1%} of test "
            f"cycles at width {m['test']['interval_width'][calib]:.3f} ({calib}-level calibration). "
            "Coverage holds on average, not for every cell: errors are mostly a per-cell offset. "
            f"Trained on discharge currents of {lo:.1f}-{hi:.1f} A (HUST protocol, LFP cells); "
            "other protocols or chemistries need re-training."
        )
    with st.expander("Prediction table"):
        st.dataframe(pd.DataFrame({"cycle": cycles, **({"measured_soh": soh} if soh is not None else {}),
                                   "soh": est, "lower": [p["lower"] for p in preds],
                                   "upper": [p["upper"] for p in preds],
                                   "width_mah": [p["width_mah"] for p in preds],
                                   "used_fingerprint": [p["used_fingerprint"] for p in preds]}),
                     use_container_width=True)


# ── Layout ────────────────────────────────────────────────────────────────────
tab_window, tab_full = st.tabs(["Partial window (current model)", "Full-discharge model (deprecated)"])
with tab_window:
    render_window_tab()
with tab_full:
    render_full_discharge_tab()
