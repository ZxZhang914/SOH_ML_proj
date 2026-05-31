"""
Battery SOH Prediction & Explainability Dashboard
Run: streamlit run app/dashboard.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pickle
import numpy as np
import pandas as pd
import shap
import streamlit as st
import xgboost as xgb
import plotly.graph_objects as go
import matplotlib.pyplot as plt

# ── Constants ─────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent
MODEL_PATH  = ROOT / "models" / "xgboost_soh.json"
SCALER_PATH = ROOT / "models" / "scaler.pkl"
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


# ── Model loading ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = xgb.XGBRegressor()
    model.load_model(MODEL_PATH)
    return model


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

# ── Guard: model not trained ──────────────────────────────────────────────────
if not MODEL_PATH.exists():
    st.warning("Model not found — run `notebooks/02_modeling.ipynb` first.")
    st.stop()

# ── Predict ───────────────────────────────────────────────────────────────────
model = load_model()
X = df[FEATURE_COLS].values
df["soh_pred"] = model.predict(X)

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
eol_mask = df["soh_pred"] <= 0.8
if eol_mask.any():
    eol_cycle = df.index[eol_mask][0]
    st.info(f"Estimated EOL (SOH ≤ 80%): **cycle {eol_cycle}**")

# ── SOH curve ─────────────────────────────────────────────────────────────────
st.plotly_chart(soh_curve(df), use_container_width=True)

# ── SHAP ─────────────────────────────────────────────────────────────────────
st.subheader("SHAP Explanations")

explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

tab1, tab2 = st.tabs(["Feature importance", "Single-cycle waterfall"])

with tab1:
    fig1, ax1 = plt.subplots(figsize=(7, 4))
    shap.summary_plot(shap_values, X, feature_names=FEATURE_COLS,
                      plot_type="bar", show=False)
    ax1.set_xlabel("Mean |SHAP value|")
    st.pyplot(fig1, use_container_width=True)

with tab2:
    cycle_idx = st.slider("Cycle index", 0, len(df) - 1, min(50, len(df) - 1))
    fig2, ax2 = plt.subplots(figsize=(7, 4))
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values[cycle_idx],
            base_values=float(explainer.expected_value),
            data=X[cycle_idx],
            feature_names=FEATURE_COLS,
        ),
        show=False,
    )
    st.pyplot(fig2, use_container_width=True)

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
