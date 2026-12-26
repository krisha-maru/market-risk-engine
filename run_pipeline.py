"""End-to-end pipeline: collect -> clean -> store -> model -> report.
Usage:  python run_pipeline.py              (live Yahoo Finance data)
        python run_pipeline.py --synthetic  (offline test data)
        python run_pipeline.py --cached     (reuse data/raw/prices_raw.csv)
"""
import argparse
import json
import numpy as np
import pandas as pd
import config
from src import (data_loader as dl, db, portfolio as pf, volatility as vol,
                 var_historical as vh, var_parametric as vp, var_montecarlo as vm,
                 attribution as at, stress as st, backtest as bt, plots)

p = argparse.ArgumentParser()
p.add_argument("--synthetic", action="store_true")
p.add_argument("--cached", action="store_true")
p.add_argument("--fred", action="store_true", help="also download FRED rates")
p.add_argument("--no-mc-backtest", action="store_true", help="skip slow MC backtest")
args = p.parse_args()
for d in (config.DATA_RAW, config.DATA_PROC, config.FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------ 1. collect + clean + store
tickers = list(config.ASSETS) + [config.BENCHMARK]
if args.synthetic:
    raw = dl.synthetic_prices(list(config.ASSETS))
elif args.cached:
    raw = dl.load_cached_prices()
else:
    raw = dl.download_prices(tickers)
full, aligned, report = dl.clean_prices(raw)
print("DATA QUALITY:", json.dumps(report, indent=2, default=str)[:3000])
for a_ in report["repairs"]:
    print("  [repair]", a_)
(config.DATA_PROC / "data_quality.json").write_text(json.dumps(report, indent=2, default=str))

asset_cols = list(config.ASSETS)
R_all = dl.to_returns(aligned)
R, bench = R_all[asset_cols], R_all[config.BENCHMARK]
bad = (R.abs() > 0.25).sum()
if bad.any():
    print('\nWARNING: returns >25% remain after cleaning (inspect prices):', bad[bad > 0].to_dict())
db.write(aligned, "prices")
db.write(R_all, "returns")
if args.fred:
    db.write(dl.load_fred(), "macro_fred")

# ------------------------------------------------ 2. portfolio
port = pf.Portfolio.from_config(R)
w, N = port.weights, port.notional
db.write(w.rename("weight").to_frame(), "portfolio_weights", index_label="asset")
stats_tbl = pd.Series(port.stats())
print("\nPORTFOLIO STATS\n", stats_tbl.round(4))
plots.plot_performance(port)

# ------------------------------------------------ 3. volatility / correlation
r = port.port_returns
plots.plot_vol(r, vol.rolling_vol(r, 63), vol.ewma_vol(r))
cov_s = vol.cov_matrix(R, config.WINDOW)
corr = vol.corr_matrix(R, config.WINDOW)
print("\nCovariance PSD:", vol.is_psd(cov_s))
plots.plot_corr(corr)
cov_e = pd.DataFrame(vol.ewma_cov_series(R.values)[-1], index=R.columns, columns=R.columns)

# ------------------------------------------------ 4. VaR / ES table, all methods
rows = []
Rw = r.iloc[-config.WINDOW:]
for a in config.ALPHAS:
    for h in config.HORIZONS:
        kw = dict(alpha=a, horizon=h, notional=N)
        rows.append(("Historical", a, h, vh.hist_var(r, window=config.WINDOW, **kw),
                     vh.hist_es(r, window=config.WINDOW, **kw)))
        for lbl, C in (("Parametric-Normal (sample)", cov_s), ("Parametric-Normal (EWMA)", cov_e)):
            rows.append((lbl, a, h, vp.parametric_var(w.values, C.values, **kw),
                         vp.parametric_es(w.values, C.values, **kw)))
        rows.append(("Parametric-t", a, h,
                     vp.parametric_var(w.values, cov_s.values, dist="t", nu=config.T_DOF, **kw),
                     vp.parametric_es(w.values, cov_s.values, dist="t", nu=config.T_DOF, **kw)))
        for dist in ("normal", "t"):
            v, e = vm.mc_var_es(w.values, cov_s.values, a, h, N, config.N_SIM, dist,
                                config.T_DOF, config.SEED)
            rows.append((f"MonteCarlo-{dist}", a, h, v, e))
var_tbl = pd.DataFrame(rows, columns=["method", "alpha", "horizon_days", "VaR", "ES"])
var_tbl["VaR_pct"] = var_tbl["VaR"] / N
db.write(var_tbl, "var_results", index=False)
print("\nVaR / ES (INR)\n", var_tbl.round(4).to_string(index=False))

# ------------------------------------------------ 5. attribution
attr = at.parametric_attribution(w, cov_s, 0.99, N)
assert np.isclose(attr["component_VaR"].sum(), vp.parametric_var(w.values, cov_s.values, 0.99, 1, N))
es_attr = at.historical_es_attribution(R.iloc[-config.WINDOW:], w, 0.99, N)
db.write(attr, "risk_attribution", index_label="asset")
plots.plot_attribution(attr)
print("\nRISK ATTRIBUTION (99% parametric)\n", attr.round(4))

# ------------------------------------------------ 6. stress testing
betas = st.estimate_betas(R, bench)
hyp = st.hypothetical_stress(w, betas, cov_s, N)
hist = st.historical_stress(full, w, config.BENCHMARK, betas, N)
stress_all = pd.concat([hist.assign(type="historical"), hyp.assign(type="hypothetical")])
db.write(stress_all, "stress_results", index_label="scenario")
plots.plot_stress(hyp, "Hypothetical stress"); plots.plot_stress(hist, "Historical stress")
print("\nSTRESS\n", stress_all[["pnl", "pct", "worst_asset", "type"]].round(4))

# ------------------------------------------------ 7. backtesting
methods = [m for m in bt.METHODS if not (args.no_mc_backtest and m == "monte_carlo")]
series, summ = [], []
for a in config.ALPHAS:
    for m in methods:
        res = bt.rolling_var_forecasts(R, w.values, a, m)
        s = bt.summarize(res, a); s.update(method=m, alpha=a); summ.append(s)
        series.append(res.assign(method=m, alpha=a))
        if m in ("parametric", "ewma") and a == 0.99:
            plots.plot_backtest(res, f"{m} VaR 99% backtest", f"backtest_{m}_99")
series = pd.concat(series).reset_index()
summ = pd.DataFrame(summ).set_index(["method", "alpha"])
db.write(series, "backtest_series", index=False)
db.write(summ.reset_index(), "backtest_summary", index=False)
print("\nBACKTEST SUMMARY\n", summ[["days", "expected_exceptions", "exceptions", "kupiec_p",
      "christoffersen_p", "basel_zone_last250", "verdict"]].round(4))

# ------------------------------------------------ 8. regime comparison
reg_rows = []
for name, (s, e) in config.REGIMES.items():
    seg = series[(series["date"] >= s) & (series["date"] <= e)]
    for (m, a), g in seg.groupby(["method", "alpha"]):
        reg_rows.append(dict(regime=name, method=m, alpha=a, days=len(g),
                             exception_rate=g["exception"].mean(),
                             avg_VaR_inr=g["var"].mean() * N))
regime = pd.DataFrame(reg_rows)
db.write(regime, "regime_comparison", index=False)
print("\nREGIME COMPARISON (99%)\n", regime[regime.alpha == 0.99].round(4).to_string(index=False))

# ------------------------------------------------ 9. text report + csv
for n, d in dict(var=var_tbl, attribution=attr, stress=stress_all,
                 backtest=summ.reset_index(), regimes=regime).items():
    d.to_csv(config.REPORTS / f"{n}.csv")
(config.REPORTS / "risk_report.md").write_text(
    f"# Daily Market Risk Report\nNotional: INR {N:,.0f} | Sample: {report['sample_start']} to "
    f"{report['sample_end']}\n\n## VaR / ES\n```\n{var_tbl.round(4).to_string(index=False)}\n```\n"
    f"## Risk attribution (99% parametric)\n```\n{attr.round(4).to_string()}\n```\n"
    f"## Stress tests\n```\n{stress_all[['pnl','pct','worst_asset','type']].round(4).to_string()}\n```\n"
    f"## Backtest\n```\n{summ.round(4).to_string()}\n```\n")
print("\nDone. Outputs in reports/ and data/risk.db")
