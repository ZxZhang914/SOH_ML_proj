"""
Battery SOH Prediction & Explainability Dashboard
Run: streamlit run app/dashboard.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import os

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go

# ── Constants ─────────────────────────────────────────────────────────────────
API_URL     = os.environ.get("SOH_API_URL", "http://127.0.0.1:8000")
SAMPLE_PATH = Path(__file__).parent / "sample_data.csv"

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


def call_api(endpoint: str, features: pd.DataFrame) -> dict:
    try:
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


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Battery SOH Dashboard",
    page_icon="🔋",
    layout="wide",
)

st.title("🔋 Battery State of Health Dashboard")
st.caption("Upload a cycle feature CSV to predict SOH, visualize degradation, and explore SHAP explanations.")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Data source")
    if st.button("⚡ Load sample data", use_container_width=True,
                 help="Load 5 pre-computed cells from the HUST dataset"):
        st.session_state["df_raw"] = pd.read_csv(SAMPLE_PATH)

    st.markdown("— or —")
    uploaded = st.file_uploader(
        "Upload your own CSV",
        type="csv",
        help=f"Required columns: {', '.join(FEATURE_COLS)}",
    )
    if uploaded is not None:
        st.session_state["df_raw"] = pd.read_csv(uploaded)

    st.markdown("---")
    st.markdown("**Required columns**")
    for c in FEATURE_COLS:
        st.markdown(f"- `{c}`")
    st.markdown("---")
    with open(SAMPLE_PATH, "rb") as f:
        st.download_button("⬇ Download sample CSV", f, file_name="sample_data.csv",
                           mime="text/csv", use_container_width=True)

# ── Load data from session state ─────────────────────────────────────────────
if "df_raw" not in st.session_state:
    st.info("Click **⚡ Load sample data** or upload your own CSV in the sidebar.")
    st.stop()

df_raw = st.session_state["df_raw"]
missing = [c for c in FEATURE_COLS if c not in df_raw.columns]
if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()

# ── Cell selector (if multi-cell file) ───────────────────────────────────────
if "cell_id" in df_raw.columns:
    cell_ids = sorted(df_raw["cell_id"].unique())
    selected_cell = st.sidebar.selectbox("Select cell", cell_ids)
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
    cycle_idx = st.slider("Cycle index", 0, len(df) - 1, min(50, len(df) - 1))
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
    "Feature to plot",
    FEATURE_COLS,
    format_func=lambda c: FEATURE_LABELS.get(c, c),
)
st.plotly_chart(feature_trend(df, feat_choice), use_container_width=True)

# ── Raw data ──────────────────────────────────────────────────────────────────
with st.expander("Raw data"):
    st.dataframe(df, use_container_width=True)
