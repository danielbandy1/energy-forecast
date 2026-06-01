"""
Energy Demand Forecasting — AEP PJM hourly (2004–2018)
Streamlit dashboard: actuals vs predictions, 24-hour forecast, feature importance.
"""
from __future__ import annotations
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.features import FEATURE_COLS, TARGET, build_features

MODEL_PATH   = pathlib.Path("models/lgbm_energy.txt")
RESULTS_PATH = pathlib.Path("models/results.json")
PRED_PATH    = pathlib.Path("models/test_predictions.csv")
RAW_PATH     = pathlib.Path("data/raw/AEP_hourly.csv")

st.set_page_config(page_title="Energy Demand Forecast", page_icon="⚡", layout="wide")

# ── Load model and data ──────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return lgb.Booster(model_file=str(MODEL_PATH))


@st.cache_data
def load_results():
    if not RESULTS_PATH.exists():
        return {}
    with open(RESULTS_PATH) as f:
        return json.load(f)


@st.cache_data
def load_raw():
    df = pd.read_csv(RAW_PATH, parse_dates=["Datetime"])
    return df.sort_values("Datetime").reset_index(drop=True)


@st.cache_data
def load_predictions():
    if not PRED_PATH.exists():
        return None
    df = pd.read_csv(PRED_PATH, parse_dates=["Datetime"])
    return df.sort_values("Datetime").reset_index(drop=True)


model   = load_model()
results = load_results()
raw_df  = load_raw()
pred_df = load_predictions()

# ── Header ───────────────────────────────────────────────────────────────────

st.title("⚡ Energy Demand Forecasting")
st.caption("AEP Ohio · PJM Interconnection · LightGBM + lag/cyclical features · 2018 hold-out test")

if not MODEL_PATH.exists():
    st.warning("Model not found. Run `python -m src.train` first.")
    st.stop()

# ── Metrics row ──────────────────────────────────────────────────────────────

c1, c2, c3, c4 = st.columns(4)
c1.metric("Test MAPE",
          f"{results.get('mape_pct', '—')}%",
          help="Mean Absolute Percentage Error on 2018 hold-out")
c2.metric("Test RMSE",
          f"{results.get('rmse_mw', '—')} MW",
          help="Root Mean Squared Error")
c3.metric("Test MAE",
          f"{results.get('mae_mw', '—')} MW",
          help="Mean Absolute Error")
c4.metric("Training period",
          "2004 – 2016",
          help="Val 2017 · Test 2018")

st.divider()

# ── Tab layout ───────────────────────────────────────────────────────────────

tab_test, tab_forecast, tab_patterns, tab_importance = st.tabs(
    ["📈 Test Period", "🔮 24-Hour Forecast", "📅 Demand Patterns", "🔍 Feature Importance"]
)

# ── Tab 1: Test period predictions ──────────────────────────────────────────

with tab_test:
    st.subheader("Actual vs Predicted — 2018 hold-out")
    if pred_df is None:
        st.info("Run training to generate test predictions.")
    else:
        col_left, col_right = st.columns([3, 1])
        with col_right:
            months = sorted(pred_df["Datetime"].dt.month.unique())
            month_labels = {m: pd.Timestamp(2018, m, 1).strftime("%B") for m in months}
            selected_month = st.selectbox(
                "Zoom to month",
                options=[0] + months,
                format_func=lambda m: "Full year" if m == 0 else month_labels[m],
            )

        view = pred_df
        if selected_month:
            view = pred_df[pred_df["Datetime"].dt.month == selected_month]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=view["Datetime"], y=view["actual_mw"],
                                 name="Actual", line=dict(color="#1f77b4", width=1)))
        fig.add_trace(go.Scatter(x=view["Datetime"], y=view["pred_mw"],
                                 name="Predicted", line=dict(color="#ff7f0e", width=1, dash="dot")))
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0),
                          legend=dict(orientation="h", y=1.08),
                          yaxis_title="MW", xaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)

        mape_val = float(np.mean(np.abs(
            (view["actual_mw"] - view["pred_mw"]) / view["actual_mw"]
        )) * 100)
        st.caption(f"Displayed window MAPE: **{mape_val:.2f}%**  ·  "
                   f"{len(view):,} hourly readings")

# ── Tab 2: 24-hour forecast ──────────────────────────────────────────────────

with tab_forecast:
    st.subheader("Forecast Next 24 Hours")
    st.caption(
        "Select a date within 2018. The model predicts the next 24 hours "
        "using actual historical values as lag inputs."
    )

    feat_df = build_features(raw_df)
    test_dates = feat_df.loc[feat_df["year"] == 2018, "Datetime"]
    min_date = test_dates.min().date()
    max_date = (test_dates.max() - pd.Timedelta(hours=24)).date()

    sel_date = st.date_input("Start date", value=min_date,
                             min_value=min_date, max_value=max_date)
    sel_dt = pd.Timestamp(sel_date)

    idx_start = feat_df.index[feat_df["Datetime"] == sel_dt]
    if len(idx_start) == 0:
        st.warning("Date not in dataset.")
    else:
        start_i = idx_start[0]
        window = feat_df.iloc[start_i : start_i + 24]
        X_win = window[FEATURE_COLS]
        valid_mask = X_win.notna().all(axis=1)
        if valid_mask.sum() < 24:
            st.warning("Not enough lag history at this date. Try a later date.")
        else:
            preds = model.predict(X_win[valid_mask])
            actuals = window.loc[valid_mask.values, TARGET].values
            times = window.loc[valid_mask.values, "Datetime"].values

            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=times, y=actuals,
                                      name="Actual", mode="lines+markers",
                                      line=dict(color="#1f77b4")))
            fig2.add_trace(go.Scatter(x=times, y=preds,
                                      name="Forecast", mode="lines+markers",
                                      line=dict(color="#ff7f0e", dash="dot")))
            fig2.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0),
                               legend=dict(orientation="h", y=1.08),
                               yaxis_title="MW")
            st.plotly_chart(fig2, use_container_width=True)

            win_mape = float(np.mean(np.abs((actuals - preds) / actuals)) * 100)
            peak_err = float(np.max(np.abs(actuals - preds)))
            c1f, c2f, c3f = st.columns(3)
            c1f.metric("24h MAPE", f"{win_mape:.2f}%")
            c2f.metric("Peak error", f"{peak_err:.0f} MW")
            c3f.metric("Forecast peak", f"{preds.max():.0f} MW")

# ── Tab 3: Demand patterns ───────────────────────────────────────────────────

with tab_patterns:
    st.subheader("Historical Demand Patterns")
    col_p1, col_p2 = st.columns(2)

    with col_p1:
        st.markdown("**Average demand by hour of day**")
        hourly = raw_df.groupby(raw_df["Datetime"].dt.hour)["AEP_MW"].mean().reset_index()
        hourly.columns = ["Hour", "Avg MW"]
        fig3 = px.bar(hourly, x="Hour", y="Avg MW", color="Avg MW",
                      color_continuous_scale="Blues")
        fig3.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0),
                           coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)

    with col_p2:
        st.markdown("**Average demand by day of week**")
        raw_df["dow"] = raw_df["Datetime"].dt.dayofweek
        dow = raw_df.groupby("dow")["AEP_MW"].mean().reset_index()
        dow["Day"] = dow["dow"].map({0:"Mon",1:"Tue",2:"Wed",3:"Thu",4:"Fri",5:"Sat",6:"Sun"})
        fig4 = px.bar(dow, x="Day", y="AEP_MW", color="AEP_MW",
                      color_continuous_scale="Blues")
        fig4.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0),
                           coloraxis_showscale=False, yaxis_title="Avg MW")
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown("**Monthly average demand (all years)**")
    raw_df["month"] = raw_df["Datetime"].dt.month
    monthly = raw_df.groupby("month")["AEP_MW"].mean().reset_index()
    monthly["Month"] = monthly["month"].apply(lambda m: pd.Timestamp(2000, m, 1).strftime("%b"))
    fig5 = px.line(monthly, x="Month", y="AEP_MW", markers=True)
    fig5.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Avg MW")
    st.plotly_chart(fig5, use_container_width=True)

# ── Tab 4: Feature importance ────────────────────────────────────────────────

with tab_importance:
    st.subheader("Feature Importance (LightGBM gain)")
    imp = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance": model.feature_importance(importance_type="gain"),
    }).sort_values("importance", ascending=True).tail(20)

    fig6 = px.bar(imp, x="importance", y="feature", orientation="h",
                  color="importance", color_continuous_scale="Oranges")
    fig6.update_layout(height=480, margin=dict(l=0, r=0, t=10, b=0),
                       coloraxis_showscale=False, xaxis_title="Gain", yaxis_title=None)
    st.plotly_chart(fig6, use_container_width=True)
    st.caption(
        "Lag features (lag_24h, lag_168h) dominate — the strongest signal for "
        "hourly energy demand is what demand was at the same time yesterday and last week."
    )

# ── Footer ───────────────────────────────────────────────────────────────────

with st.expander("Model details"):
    st.markdown(f"""
**Dataset:** AEP Ohio (PJM Interconnection) · {len(raw_df):,} hourly readings · CC0 license
**Train:** 2004–2016 · **Val:** 2017 · **Test:** 2018
**Features ({len(FEATURE_COLS)}):** calendar (hour/DOW/month, cyclically encoded), lag (1h/24h/168h/336h),
rolling stats (24h/168h/720h mean + 24h std), lag differences
**Model:** LightGBM · Optuna {results.get("n_rounds", "—")} rounds
**Test MAPE:** {results.get("mape_pct", "—")}% · **RMSE:** {results.get("rmse_mw", "—")} MW
**Relevance:** Short-term load forecasting (STLF) is a core problem for ISOs, utilities, and
energy retailers like E Source — accurate demand curves drive dispatch decisions and customer rate design.
""")
