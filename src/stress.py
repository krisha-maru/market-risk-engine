"""Stress testing: historical replay + hypothetical shocks.

Mapping logic (document this in your README):
  asset shock = beta_i * equity_shock                       (beta vs Nifty, estimated from data)
              + [bond only] -D*dy + 0.5*C*dy^2              (duration/convexity approximation)
              + fx_exposure_i * INR_depreciation            (e.g. gold ETF priced off USD gold)
Limitations: betas are unconditional (they rise in crises); no credit/liquidity effects.
"""
import numpy as np
import pandas as pd
import config
from src.var_parametric import parametric_var


def estimate_betas(R: pd.DataFrame, bench: pd.Series):
    b = bench.reindex(R.index)
    return R.apply(lambda c: c.cov(b) / b.var())


def bond_price_change(duration, convexity, dy):
    return -duration * dy + 0.5 * convexity * dy**2


def apply_scenario(weights: pd.Series, betas: pd.Series, scen: dict, notional):
    eq = scen.get("equity", 0.0)
    dy = scen.get("rates_bp", 0.0) / 1e4
    fx = scen.get("fx", 0.0)
    shocks = {}
    for a in weights.index:
        m = config.ASSETS[a]
        s = betas[a] * eq + m.get("fx_exposure", 0.0) * fx
        if m["cls"] == "bond":
            s += bond_price_change(m["duration"], m["convexity"], dy)
        shocks[a] = s
    shocks = pd.Series(shocks)
    pnl = weights * shocks * notional
    return shocks, pnl


def hypothetical_stress(weights, betas, cov, notional, scenarios=None, alpha=0.99):
    rows = []
    for name, scen in (scenarios or config.HYP_SCENARIOS).items():
        if "vol_mult" in scen:      # covariance scaling: sigma x m => Sigma x m^2
            base = parametric_var(weights.values, cov.values, alpha, 1, notional)
            stressed = parametric_var(weights.values, cov.values * scen["vol_mult"] ** 2,
                                      alpha, 1, notional)
            rows.append(dict(scenario=name, pnl=-stressed, pct=-stressed / notional,
                             worst_asset="(all)", worst_asset_pnl=np.nan,
                             note=f"1d {alpha:.0%} VaR rises {base:,.0f} -> {stressed:,.0f}"))
            continue
        _, pnl = apply_scenario(weights, betas, scen, notional)
        rows.append(dict(scenario=name, pnl=pnl.sum(), pct=pnl.sum() / notional,
                         worst_asset=pnl.idxmin(), worst_asset_pnl=pnl.min(), note=""))
    return pd.DataFrame(rows).set_index("scenario")


def historical_stress(prices_full, weights, benchmark, betas, notional, windows=None):
    """Replay crisis windows on today's weights. Assets not listed during a window are
    proxied by beta * benchmark return (flagged in `proxied`)."""
    rows = []
    for name, (s, e) in (windows or config.HIST_SCENARIOS).items():
        seg = prices_full.loc[s:e]
        bench = seg[benchmark].dropna() if benchmark in seg else pd.Series(dtype=float)
        if len(bench) < 2:
            rows.append(dict(scenario=name, pnl=np.nan, pct=np.nan, worst_asset="no data",
                             worst_asset_pnl=np.nan, proxied="n/a"))
            continue
        b_ret = bench.iloc[-1] / bench.iloc[0] - 1
        rets, proxied = {}, []
        for a in weights.index:
            col = seg[a].dropna() if a in seg else pd.Series(dtype=float)
            ok = len(col) >= 2 and col.index[0] <= pd.Timestamp(s) + pd.Timedelta(days=7)
            if ok:
                rets[a] = col.iloc[-1] / col.iloc[0] - 1
            else:
                rets[a] = betas[a] * b_ret
                proxied.append(a)
        pnl = weights * pd.Series(rets) * notional
        rows.append(dict(scenario=name, pnl=pnl.sum(), pct=pnl.sum() / notional,
                         worst_asset=pnl.idxmin(), worst_asset_pnl=pnl.min(),
                         proxied=", ".join(proxied) or "none"))
    return pd.DataFrame(rows).set_index("scenario")
