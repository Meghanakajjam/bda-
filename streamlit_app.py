"""
Streamlit demo for the GOLDBEES forecasting project.

It reads the two files the notebook writes and does NOT load TimesFM 3.0 or Chronos-2,
because those need a GPU and 1+ GB of weights. So: run the notebook first, then this app.

    streamlit run streamlit_app.py

Files expected (produced by goldbees_forecast_colab.ipynb, Step 11/12):
    outputs/metrics.csv       one row per (model, group, mode, horizon)
    outputs/results_long.csv  one row per (model, group, mode, horizon, origin)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

OUT_DIR = Path("outputs")
METRICS_PATH = OUT_DIR / "metrics.csv"
RESULTS_PATH = OUT_DIR / "results_long.csv"

st.set_page_config(page_title="GOLDBEES forecast explorer", layout="wide")


@st.cache_data
def load_data(metrics_mtime: float, results_mtime: float):
    metrics = pd.read_csv(METRICS_PATH, parse_dates=["origin_date", "target_date"])
    results = pd.read_csv(RESULTS_PATH, parse_dates=["origin_date", "target_date"])
    return metrics, results


def main():
    st.title("GOLDBEES (Nippon India ETF Gold BeES) - forecast explorer")
    st.caption(
        "Point-forecast accuracy only. Nothing here is a trading signal, a profitability "
        "claim, or investment advice."
    )

    if not METRICS_PATH.exists() or not RESULTS_PATH.exists():
        st.error(
            f"Missing {METRICS_PATH} or {RESULTS_PATH}. Run the notebook (cells up to "
            "'Step 12 - Results tables') first, then relaunch this app."
        )
        return

    metrics, results = load_data(METRICS_PATH.stat().st_mtime, RESULTS_PATH.stat().st_mtime)

    # ---------- controls ----------
    with st.sidebar:
        st.header("Forecast settings")
        horizon = st.selectbox("Horizon (trading days)", sorted(metrics.horizon.unique()))
        models = sorted(metrics.loc[metrics.horizon == horizon, "model"].unique())
        model = st.selectbox("Model", models)
        groups = sorted(metrics.loc[(metrics.horizon == horizon) & (metrics.model == model),
                                    "group"].unique())
        group = st.selectbox("Predictor group", groups)
        modes = sorted(metrics.loc[(metrics.horizon == horizon) & (metrics.model == model)
                                   & (metrics.group == group), "mode"].unique())
        mode = st.selectbox("Mode", modes)
        st.divider()
        st.caption(
            "`cov` = predictors as past-only covariates. `joint` = predictors forecast as "
            "extra target variates. `uni` = no predictors."
        )

    # ---------- key numbers ----------
    row = metrics[(metrics.horizon == horizon) & (metrics.model == model)
                  & (metrics.group == group) & (metrics["mode"] == mode)]
    if row.empty:
        st.warning("No metrics for this combination.")
        return
    r = row.iloc[0]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("MAE (INR)", f"{r.MAE:.2f}")
    c2.metric("RMSE (INR)", f"{r.RMSE:.2f}")
    c3.metric("MAPE", f"{r.MAPE:.2f}%")
    c4.metric("R2", f"{r.R2:.3f}")
    c5.metric("vs naive", f"{r.rel_MAE_vs_naive * 100:+.1f}%",
              help="Negative means the model beat the naive (last value) forecast.")

    if pd.notna(r.get("DM_p_vs_naive")):
        p = float(r.DM_p_vs_naive)
        st.caption(
            f"Diebold-Mariano vs naive (HAC, lag = h-1): p = {p:.3f}. "
            + ("Difference is statistically distinguishable at 5%." if p < 0.05
               else "Not statistically distinguishable from the naive forecast at 5%.")
        )

    # ---------- forecast vs actual ----------
    st.subheader(f"Forecast vs actual - horizon {horizon}, {model} / {group} / {mode}")
    sub = results[(results.horizon == horizon) & (results.model == model)
                  & (results.group == group) & (results["mode"] == mode)].sort_values("target_date")
    chart = sub.set_index("target_date")[["y_true", "y_pred"]].rename(
        columns={"y_true": "actual", "y_pred": "forecast"})
    st.line_chart(chart)

    err = (sub.y_pred - sub.y_true)
    col1, col2 = st.columns(2)
    with col1:
        st.caption("Error distribution (forecast - actual, INR)")
        st.bar_chart(pd.DataFrame({"error": err.values},
                                  index=sub.origin_date.values).tail(120))
    with col2:
        st.caption("Largest 10 misses")
        worst = sub.assign(abs_err=err.abs()).nlargest(10, "abs_err")
        st.dataframe(worst[["origin_date", "target_date", "y_true", "y_pred", "abs_err"]],
                     hide_index=True, use_container_width=True)

    # ---------- comparison ----------
    st.subheader("All configurations at this horizon")
    view = (metrics[metrics.horizon == horizon]
            .sort_values("MAE")[["model", "group", "mode", "n", "MAE", "RMSE", "MAPE",
                                 "sMAPE", "R2", "rel_MAE_vs_naive", "DM_p_vs_naive"]])
    st.dataframe(view, hide_index=True, use_container_width=True)

    st.subheader("Ablation: MAE by predictor group")
    abl = (metrics[metrics.horizon == horizon]
           .assign(config=lambda d: d.model + " / " + d["mode"])
           .pivot_table(index="config", columns="group", values="MAE"))
    st.bar_chart(abl)

    st.caption(
        f"Test window: {results.target_date.min():%Y-%m-%d} to "
        f"{results.target_date.max():%Y-%m-%d}. "
        f"Download the full table: outputs/metrics.csv"
    )


if __name__ == "__main__":
    main()
