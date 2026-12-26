"""Streamlit dashboard. Run the pipeline first (python run_pipeline.py), then:
    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import streamlit as st
import config
from src import (db, portfolio as pf, volatility as vol, var_historical as vh,
                 var_parametric as vp, var_montecarlo as vm, attribution as at, plots)

st.set_page_config(page_title="Market Risk Engine", layout="wide")
st.title("Institutional Market Risk Measurement & Stress Testing Engine")

if not config.DB_PATH.exists():
    st.error("No database found. Run `python run_pipeline.py` first.")
    st.stop()


@st.cache_data
def load():
    return db.read("returns"), db.read("var_results"), db.read("stress_results"), \
        db.read("backtest_summary"), db.read("backtest_series"), db.read("regime_comparison")


R_all, var_tbl, stress_tbl, bt_sum, bt_series, regime = load()
R = R_all[list(config.ASSETS)]
port = pf.Portfolio.from_config(R)
w, N = port.weights, port.notional

# ---- sidebar controls
alpha = st.sidebar.selectbox("Confidence", [0.95, 0.975, 0.99], index=2)
horizon = st.sidebar.selectbox("Horizon (days)", [1, 5, 10])
window = st.sidebar.slider("Estimation window (days)", 100, 1500, config.WINDOW, 50)
method = st.sidebar.selectbox("Covariance for parametric/MC", ["Sample", "EWMA"])
n_sim = st.sidebar.select_slider("MC simulations", [10_000, 50_000, 100_000, 500_000], 100_000)
st.sidebar.caption(f"Notional ₹{N:,.0f} | {R.index[0].date()} → {R.index[-1].date()}")

cov = vol.cov_matrix(R, window)
if method == "EWMA":
    cov = pd.DataFrame(vol.ewma_cov_series(R.values)[-1], index=R.columns, columns=R.columns)
r = port.port_returns

t1, t2, t3, t4 = st.tabs(["VaR & ES report", "Correlation & risk contribution",
                          "Stress testing", "Backtesting"])

with t1:
    kw = dict(alpha=alpha, horizon=horizon, notional=N)
    mc_n = vm.mc_var_es(w.values, cov.values, alpha, horizon, N, n_sim, "normal")
    mc_t = vm.mc_var_es(w.values, cov.values, alpha, horizon, N, n_sim, "t", config.T_DOF)
    tbl = pd.DataFrame({
        "VaR (₹)": [vh.hist_var(r, window=window, **kw), vp.parametric_var(w.values, cov.values, **kw),
                    vp.parametric_var(w.values, cov.values, dist="t", nu=config.T_DOF, **kw),
                    mc_n[0], mc_t[0]],
        "ES (₹)": [vh.hist_es(r, window=window, **kw), vp.parametric_es(w.values, cov.values, **kw),
                   vp.parametric_es(w.values, cov.values, dist="t", nu=config.T_DOF, **kw),
                   mc_n[1], mc_t[1]],
    }, index=["Historical", "Parametric (normal)", "Parametric (Student-t)",
              "Monte Carlo (normal)", "Monte Carlo (Student-t)"])
    tbl["VaR % of notional"] = tbl["VaR (₹)"] / N * 100
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Historical {alpha:.1%} VaR ({horizon}d)", f"₹{tbl.iloc[0, 0]:,.0f}")
    c2.metric("Parametric VaR", f"₹{tbl.iloc[1, 0]:,.0f}")
    c3.metric("Parametric ES", f"₹{tbl.iloc[1, 1]:,.0f}")
    st.dataframe(tbl.style.format({"VaR (₹)": "{:,.0f}", "ES (₹)": "{:,.0f}",
                                   "VaR % of notional": "{:.2f}"}), width="stretch")
    st.subheader("Volatility: rolling vs EWMA")
    st.line_chart(pd.DataFrame({"Rolling 63d": vol.rolling_vol(r, 63), "EWMA": vol.ewma_vol(r)}))
    st.subheader("Cumulative performance")
    st.line_chart(port.cumulative)
    st.json({k: round(float(v), 4) for k, v in port.stats().items()}, expanded=False)

with t2:
    import matplotlib.pyplot as plt
    corr = vol.corr_matrix(R, window)
    attr = at.parametric_attribution(w, cov, alpha, N)
    a, b = st.columns(2)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.index, fontsize=7)
    fig.colorbar(im)
    a.pyplot(fig)
    b.dataframe(attr.style.format({"weight": "{:.1%}", "marginal_VaR": "{:.4f}",
                "component_VaR": "{:,.0f}", "pct_contribution": "{:.1%}",
                "risk_to_weight_ratio": "{:.2f}"}), width="stretch")
    st.bar_chart(attr[["weight", "pct_contribution"]])
    st.caption("Component VaRs sum exactly to total parametric VaR (Euler allocation).")

with t3:
    st.dataframe(stress_tbl.style.format({"pnl": "{:,.0f}", "pct": "{:.2%}",
                 "worst_asset_pnl": "{:,.0f}"}), width="stretch")
    st.bar_chart(stress_tbl["pnl"].dropna())
    st.caption("Historical windows with 'proxied' assets use beta × Nifty return where "
               "the asset did not exist. See stress.py docstring for the shock mapping.")

with t4:
    bt_a = st.selectbox("Backtest confidence", [0.95, 0.99], index=1)
    s = bt_sum[bt_sum.alpha == bt_a].set_index("method")
    st.dataframe(s[["days", "expected_exceptions", "exceptions", "exception_rate", "kupiec_p",
                    "christoffersen_p", "cond_coverage_p", "basel_zone_last250", "verdict"]]
                 .style.format({"expected_exceptions": "{:.1f}", "exception_rate": "{:.2%}",
                                "kupiec_p": "{:.3f}", "christoffersen_p": "{:.3f}",
                                "cond_coverage_p": "{:.3f}"}), width="stretch")
    m = st.selectbox("Method", s.index.tolist(), index=min(3, len(s) - 1))
    g = bt_series[(bt_series.method == m) & (bt_series.alpha == bt_a)]
    st.line_chart(pd.DataFrame({"Actual loss %": -g["ret"] * 100, "VaR %": g["var"] * 100}))
    st.write(f"Exceptions: {int(g['exception'].sum())} dates")
    st.dataframe(g[g.exception == 1][["ret", "var"]].tail(25))
    st.subheader("Regime comparison")
    st.dataframe(regime[regime.alpha == bt_a].pivot(index="method", columns="regime",
                 values="exception_rate").style.format("{:.2%}"), width="stretch")
