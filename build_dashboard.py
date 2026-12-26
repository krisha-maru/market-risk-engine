"""Build a standalone, professional HTML dashboard from data/risk.db.
Usage: python run_pipeline.py && python build_dashboard.py   -> reports/dashboard.html
"""
import json
import numpy as np
import pandas as pd
import config
from src import db, portfolio as pf, volatility as vol


def records(df):
    return json.loads(df.to_json(orient="records"))


def main():
    R_all = db.read("returns")
    R = R_all[list(config.ASSETS)]
    port = pf.Portfolio.from_config(R)
    r, N = port.port_returns, port.notional
    var = db.read("var_results")
    attr = db.read("risk_attribution")
    stress = db.read("stress_results")
    bs = db.read("backtest_summary")
    reg = db.read("regime_comparison")
    series = db.read("backtest_series").reset_index()
    corr = vol.corr_matrix(R, config.WINDOW)

    bt = {}
    for (m, a), g in series.groupby(["method", "alpha"]):
        bt[f"{m}|{a}"] = dict(d=g["date"].dt.strftime("%Y-%m-%d").tolist(),
                              loss=(-g["ret"] * 100).round(4).tolist(),
                              var=(g["var"] * 100).round(4).tolist(),
                              ex=np.flatnonzero(g["exception"].values).tolist())
    ewma = vol.ewma_vol(r)
    roll = vol.rolling_vol(r, 63)
    clean = lambda s: [None if pd.isna(x) else round(float(x) * 100, 3) for x in s]

    # ---- auto-generated findings (derived from the data, never hand-typed)
    s99 = bs[bs.alpha == 0.99].sort_values("kupiec_p")
    w = s99.iloc[0]
    crisis = reg[(reg.regime.str.contains("Crisis")) & (reg.alpha == 0.99)].sort_values("exception_rate")
    st_h = stress.dropna(subset=["pnl"]).sort_values("pnl")
    top = attr.sort_values("pct_contribution", ascending=False).iloc[0]
    findings = [
        f"At 99%, <b>{w['method']}</b> VaR had <b>{int(w['exceptions'])}</b> exceptions vs {w['expected_exceptions']:.1f} expected "
        f"(Kupiec p = {w['kupiec_p']:.3f}) &rarr; <b>{'rejected' if w['kupiec_p'] < .05 else 'not rejected'}</b>.",
        (f"In the crisis regime the worst method breached on <b>{crisis.iloc[-1]['exception_rate']:.1%}</b> of days "
         f"({crisis.iloc[-1]['method']}) vs 1% expected." if len(crisis) else "No crisis regime in backtest sample."),
        f"Largest stress loss: <b>{st_h.index[0] if st_h.index.name else st_h.iloc[0]['scenario']}</b> at "
        f"<b>{st_h.iloc[0]['pct']:.1%}</b> of portfolio.",
        f"<b>{top['asset']}</b> carries {top['pct_contribution']:.1%} of 99% parametric VaR on a {top['weight']:.0%} weight.",
    ]
    data = dict(
        meta=dict(notional=N, start=R.index[0].strftime("%d %b %Y"), end=R.index[-1].strftime("%d %b %Y"),
                  n_obs=len(R), window=config.WINDOW, nu=config.T_DOF, lam=config.EWMA_LAMBDA),
        kpi=port.stats(), var=records(var), attr=records(attr), stress=records(stress.reset_index() if "scenario" not in stress.columns else stress),
        bs=records(bs), reg=records(reg), bt=bt, findings=findings,
        corr=dict(labels=list(corr.columns), z=corr.round(2).values.tolist()),
        ts=dict(d=r.index.strftime("%Y-%m-%d").tolist(), roll=clean(roll), ewma=clean(ewma),
                cum=[round(x, 4) for x in port.cumulative.tolist()]),
    )
    html = TEMPLATE.replace("__DATA__", json.dumps(data, allow_nan=False))
    out = config.REPORTS / "dashboard.html"
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size/1024:.0f} KB)")


TEMPLATE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Market Risk Measurement &amp; Stress Testing Engine</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
:root{--bg:#f4f6f9;--card:#fff;--ink:#14213d;--mut:#5b6b7f;--line:#e3e8ef;--navy:#14213d;--blue:#2f6fb0;--red:#c0392b;--grn:#2e8b57;--amb:#d68910}
@media(prefers-color-scheme:dark){:root{--bg:#0d1420;--card:#161f2e;--ink:#e8edf5;--mut:#93a1b5;--line:#26324a;--navy:#0a101a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 Inter,"Segoe UI",system-ui,sans-serif}
header{background:var(--navy);color:#fff;padding:26px 32px}header h1{margin:0;font-size:22px;letter-spacing:.2px}
header p{margin:4px 0 0;color:#aebbd0;font-size:13px}main{max-width:1280px;margin:0 auto;padding:22px 24px 48px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:18px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kpi small{color:var(--mut);display:block;font-size:11.5px;text-transform:uppercase;letter-spacing:.5px}.kpi b{font-size:22px}
.tabs{display:flex;gap:4px;border-bottom:1px solid var(--line);margin-bottom:18px;flex-wrap:wrap}
.tabs button{background:none;border:0;padding:10px 16px;font:inherit;color:var(--mut);cursor:pointer;border-bottom:2px solid transparent}
.tabs button.on{color:var(--blue);border-color:var(--blue);font-weight:600}
.tab{display:none}.tab.on{display:block}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin-bottom:16px}
.card h3{margin:0 0 4px;font-size:15px}.card p.sub{margin:0 0 12px;color:var(--mut);font-size:12.5px}
.ctl{display:flex;gap:10px;margin-bottom:10px;flex-wrap:wrap}select{padding:6px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink);font:inherit}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:7px 10px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--mut);font-weight:600;font-size:11.5px;text-transform:uppercase;letter-spacing:.4px}
.scroll{overflow-x:auto}.chart{position:relative;height:300px}
.badge{padding:2px 9px;border-radius:99px;font-size:11.5px;font-weight:600}.pass,.green{background:#e3f4ea;color:#1d6b40}.fail,.red{background:#fbe4e1;color:#a32d20}.yellow{background:#fcf1d9;color:#8a5a00}
@media(prefers-color-scheme:dark){.pass,.green{background:#173a2a;color:#7fd4a0}.fail,.red{background:#47201c;color:#f09a90}.yellow{background:#463613;color:#f0c97a}}
ul.find{margin:0;padding-left:18px}ul.find li{margin:6px 0}.hm td{text-align:center;font-size:11px;padding:6px 4px;border:1px solid var(--card)}
.m h4{margin:14px 0 4px}.m p,.m li{color:var(--mut)}code{background:var(--bg);padding:1px 6px;border-radius:4px}
footer{color:var(--mut);font-size:12px;text-align:center;margin-top:30px}

header{background:linear-gradient(120deg,var(--navy),#1d3557);border-bottom:3px solid var(--blue)}
.eb{font-size:11px;letter-spacing:1.8px;text-transform:uppercase;color:#7fb0e6;font-weight:600}
.tabs{position:sticky;top:0;background:var(--bg);z-index:5;padding-top:6px}
.card{box-shadow:0 1px 2px rgba(20,33,61,.06)}.kpi{border-top:3px solid var(--blue);box-shadow:0 1px 2px rgba(20,33,61,.06)}
.kpi b,td,th{font-variant-numeric:tabular-nums}
details.note{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--blue);border-radius:8px;padding:10px 16px;margin-bottom:16px}
details.note summary{cursor:pointer;font-weight:600}details.note ul{margin:8px 0 2px;padding-left:18px;color:var(--mut)}details.note li{margin:4px 0}
.m .card h3{font-size:16px;border-bottom:1px solid var(--line);padding-bottom:8px;margin-bottom:10px}
.m h4{color:var(--ink);font-size:13.5px}.m p,.m li{line-height:1.6}.m code{font-size:12.5px}
.mt td,.mt th{white-space:normal;text-align:left;vertical-align:top}
.toc{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:16px}.toc a{padding:4px 12px;border:1px solid var(--line);border-radius:99px;color:var(--blue);text-decoration:none;font-size:12.5px;background:var(--card)}
.disc{border-left:4px solid var(--amb);background:var(--card);border-radius:6px;padding:10px 16px;margin:16px 0;color:var(--mut);font-size:12.5px}
</style></head><body>
<header><span class="eb">Quantitative Market Risk &middot; Portfolio Analytics</span><h1>Institutional Market Risk Measurement &amp; Stress Testing Engine</h1><p id="sub"></p></header>
<main>
<section class="kpis" id="kpis"></section>
<nav class="tabs" id="tabs">
<button data-t="ov" class="on">VaR &amp; ES</button><button data-t="rk">Correlation &amp; risk contribution</button>
<button data-t="st">Stress testing</button><button data-t="bt">Backtesting</button><button data-t="me">Methodology</button></nav>

<section class="tab on" id="ov"><details class="note" open><summary>How to read this tab</summary><ul><li><b>VaR</b> is the loss that should be exceeded on only (1 &minus; confidence) of days; <b>ES</b> is the average loss on those worst days, so ES &ge; VaR always.</li><li>The six methods estimate the <i>same</i> quantity under different assumptions. Their spread is a direct measure of <b>model risk</b>; a wide gap means the answer depends on the distributional assumption.</li><li>Normal-distribution methods tend to be lowest at 99% because real returns have fat tails; Student-t and EWMA are typically higher. Judge methods by the Backtesting tab, not by which number looks best.</li><li>10-day figures use &radic;10 scaling (parametric/Monte Carlo) or overlapping real 10-day returns (historical), so they are not exact multiples of 1-day figures.</li><li>The volatility chart shows why: EWMA reacts within days to a shock, the rolling window lags and then lingers after the shock has passed.</li></ul></details>
 <div class="card"><h3>Key findings</h3><p class="sub">Generated directly from the model outputs</p><ul class="find" id="find"></ul></div>
 <div class="card"><h3>Method comparison</h3><p class="sub">Loss on the portfolio in &#8377; lakh; ES = average loss beyond VaR</p>
  <div class="ctl"><select id="va"><option value="0.99">99% confidence</option><option value="0.95">95% confidence</option></select>
  <select id="vh"><option value="1">1-day</option><option value="10">10-day</option></select></div>
  <div class="grid"><div class="chart"><canvas id="cVar"></canvas></div><div class="scroll"><table id="tVar"></table></div></div></div>
 <div class="grid"><div class="card"><h3>Volatility: rolling vs EWMA</h3><p class="sub">Annualised portfolio volatility (%)</p><div class="chart"><canvas id="cVol"></canvas></div></div>
 <div class="card"><h3>Cumulative growth of 1</h3><p class="sub">Constant-mix portfolio, daily rebalanced</p><div class="chart"><canvas id="cCum"></canvas></div></div></div>
</section>

<section class="tab" id="rk"><details class="note" open><summary>How to read this tab</summary><ul><li><b>Correlation</b> measures co-movement. Red cells diversify poorly; near-zero or blue cells (gold, bonds) reduce portfolio risk.</li><li><b>Share of VaR</b> divides total risk across holdings using Euler allocation. A <b>risk/weight ratio</b> above 1 means the position adds more risk than its capital share; below 1 means it diversifies.</li><li>Weight is a measure of capital, not risk. Equity names with ~10% weights often carry well over 10% of the risk because they are volatile and highly correlated with each other.</li><li>Correlations are estimated over the stated window and rise in crises, so diversification benefits shown here are likely overstated in the worst markets.</li></ul></details>
 <div class="grid"><div class="card"><h3>Correlation matrix</h3><p class="sub" id="cSub"></p><div class="scroll"><table class="hm" id="tCorr"></table></div></div>
 <div class="card"><h3>Weight vs share of VaR</h3><p class="sub">99% parametric VaR, Euler allocation (components sum to total)</p><div class="chart"><canvas id="cAttr"></canvas></div></div></div>
 <div class="card scroll"><h3>Risk attribution table</h3><table id="tAttr"></table></div>
</section>

<section class="tab" id="st"><details class="note" open><summary>How to read this tab</summary><ul><li>Stress tests are <b>what-if scenarios, not forecasts</b>. They have no probability attached, which is exactly why they complement VaR.</li><li><b>Historical</b> scenarios replay actual crisis-window price moves on today&rsquo;s weights. <b>Hypothetical</b> scenarios apply designed shocks through the mapping described on this tab.</li><li>A scenario loss far larger than 99% VaR shows the tail risk VaR cannot see. Compare each scenario against 1-day and 10-day ES.</li><li>Where an asset did not exist during a historical window it is proxied by &beta; &times; Nifty return; this is flagged in the table and should be read as an approximation.</li></ul></details>
 <div class="grid"><div class="card"><h3>Scenario P&amp;L</h3><p class="sub">&#8377; crore on current weights</p><div class="chart"><canvas id="cStress"></canvas></div></div>
 <div class="card"><h3>How shocks are mapped</h3><p class="sub">Equity: &beta; &times; shock. Bonds: &minus;D&middot;&Delta;y + &frac12;C&middot;&Delta;y&sup2;. Gold: INR depreciation pass-through. Historical windows replay actual prices; assets not yet listed are proxied by &beta; &times; Nifty return. The volatility-spike row is a recomputed VaR, not a price shock.</p></div></div>
 <div class="card scroll"><h3>Scenario table</h3><table id="tStress"></table></div>
</section>

<section class="tab" id="bt"><details class="note" open><summary>How to read this tab</summary><ul><li>Each day&rsquo;s VaR is forecast using <b>only prior data</b>, then compared with the realised loss. A day where loss exceeds VaR is an <b>exception</b>.</li><li>At 99% confidence about 1% of days should be exceptions. <b>Kupiec</b> tests whether the count is right; <b>Christoffersen</b> tests whether exceptions are independent rather than bunched in crises.</li><li><b>PASS</b> means neither test rejects at the 5% level. A <b>FAIL</b> is a finding, not a bug: it identifies where the model understates risk.</li><li>The regime table shows <i>when</i> models fail. A model can pass overall yet fail badly in a crisis because calm periods dominate the sample.</li><li>Statistical power is limited: with one major crisis in the sample, treat conclusions as indicative.</li></ul></details>
 <div class="card scroll"><h3>Backtest summary</h3><p class="sub">Kupiec: correct exception rate. Christoffersen: no clustering. PASS = both p &gt; 0.05. Basel zone uses last 250 days at 99%.</p>
  <div class="ctl"><select id="ba"><option value="0.99">99%</option><option value="0.95">95%</option></select></div><table id="tBt"></table></div>
 <div class="card"><h3>Actual loss vs VaR forecast</h3><div class="ctl"><select id="bm"></select></div><div class="chart" style="height:340px"><canvas id="cBt"></canvas></div></div>
 <div class="card scroll"><h3>Exception rate by regime</h3><p class="sub">Expected rate = 1 &minus; confidence. Cells above expected are shaded.</p><table id="tReg"></table></div>
</section>

<section class="tab m" id="me">
<div class="toc"><a href="#m1">Scope</a><a href="#m2">Data</a><a href="#m3">Volatility</a><a href="#m4">VaR methods</a><a href="#m5">Expected Shortfall</a><a href="#m6">Attribution</a><a href="#m7">Stress testing</a><a href="#m8">Backtesting</a><a href="#m9">FRTB</a><a href="#m10">Limitations</a><a href="#m11">Glossary</a></div>
<div class="card" id="m1"><h3>1. Scope and philosophy</h3>
<p>This engine <b>measures</b> the market risk of a multi-asset INR portfolio; it does not forecast returns. It answers: how much could the portfolio lose over 1 or 10 days at 95% and 99% confidence, which holdings drive that risk, what happens under extreme but plausible scenarios, and whether the risk model itself is reliable.</p>
<table class="mt"><thead><tr><th>Parameter</th><th>Value</th><th>Parameter</th><th>Value</th></tr></thead><tbody>
<tr><td>Notional</td><td>&#8377;<span data-m="notional_cr"></span> crore</td><td>Sample</td><td><span data-m="start"></span> &ndash; <span data-m="end"></span></td></tr>
<tr><td>Observations</td><td data-m="n_obs"></td><td>VaR estimation window</td><td><span data-m="window"></span> days</td></tr>
<tr><td>EWMA &lambda;</td><td data-m="lam"></td><td>Student-t degrees of freedom &nu;</td><td data-m="nu"></td></tr>
<tr><td>Confidence levels</td><td>95%, 99%</td><td>Horizons</td><td>1 and 10 trading days</td></tr></tbody></table></div>

<div class="card" id="m2"><h3>2. Data, cleaning and conventions</h3>
<ul><li><b>Sources:</b> adjusted close prices from Yahoo Finance (Indian equities, Nifty ETF, gold ETF, gilt ETF, Nifty 50 index as the equity factor); FRED and RBI series are supported for rates.</li>
<li><b>Calendar alignment:</b> prices are forward-filled for at most 5 days, then rows with any missing asset are dropped (inner join). Risk estimation therefore starts when the youngest asset began trading.</li>
<li><b>Vendor-glitch repair:</b> returns beyond &plusmn;25% are screened. A jump reversed within 5 days (e.g. a split-adjustment error) is removed; a lone jump matching a round split ratio rescales the earlier history. Every action is logged.</li>
<li><b>Returns:</b> simple daily returns <code>r = P<sub>t</sub>/P<sub>t&minus;1</sub> &minus; 1</code>, chosen because they aggregate linearly: <code>r<sub>p</sub> = w&prime;r</code>.</li>
<li><b>Portfolio:</b> fixed weights rebalanced daily (constant mix). P&amp;L = notional &times; r<sub>p</sub>. Losses are positive throughout.</li>
<li><b>Annualisation:</b> 252 trading days; volatility scales by &radic;252.</li></ul></div>

<div class="card" id="m3"><h3>3. Volatility, covariance and correlation</h3>
<ul><li><b>Rolling volatility:</b> sample standard deviation over a window (63 days shown), annualised. Equal weights, so it reacts slowly and keeps reflecting a shock until it leaves the window.</li>
<li><b>EWMA (RiskMetrics):</b> <code>&sigma;&sup2;<sub>t</sub> = &lambda;&sigma;&sup2;<sub>t&minus;1</sub> + (1&minus;&lambda;)r&sup2;<sub>t&minus;1</sub></code>. The forecast for day t uses information to t&minus;1 only. Seeded with the variance of the first 30 observations. With &lambda;=0.94 the effective memory is roughly 1/(1&minus;&lambda;) &asymp; 17 days.</li>
<li><b>EWMA covariance:</b> the same recursion on cross-products, <code>&Sigma;<sub>t</sub> = &lambda;&Sigma;<sub>t&minus;1</sub> + (1&minus;&lambda;)r<sub>t&minus;1</sub>r&prime;<sub>t&minus;1</sub></code>, which keeps the matrix positive semi-definite.</li>
<li><b>Portfolio variance:</b> <code>&sigma;&sup2;<sub>p</sub> = w&prime;&Sigma;w</code>. The sample covariance matrix is checked for positive semi-definiteness (eigenvalues) before Cholesky factorisation in Monte Carlo.</li></ul></div>

<div class="card" id="m4"><h3>4. Value at Risk: three methods compared</h3>
<p><code>VaR<sub>&alpha;</sub> = &minus;Q<sub>1&minus;&alpha;</sub>(P&amp;L)</code>: the loss that is exceeded with probability 1&minus;&alpha;. It is a threshold; it says nothing about how bad losses beyond it are.</p>
<div class="scroll"><table class="mt"><thead><tr><th>Method</th><th>How it works</th><th>Key assumptions</th><th>Strengths</th><th>Weaknesses</th></tr></thead><tbody>
<tr><td><b>Historical simulation</b></td><td>Empirical quantile of the last N portfolio returns; 10-day uses overlapping compounded returns.</td><td>The recent past is representative of the future; returns are i.i.d. within the window.</td><td>No distributional assumption; captures fat tails and skew actually seen; simple to explain.</td><td>Slow to adapt; ghost effects when a crash leaves the window; noisy at 99% with few tail points.</td></tr>
<tr><td><b>Parametric (variance-covariance)</b></td><td><code>VaR = notional &times; z<sub>&alpha;</sub> &sigma;<sub>p</sub></code> with &mu;=0, using sample or EWMA covariance. A Student-t variant uses a variance-matched t quantile <code>t<sub>&alpha;,&nu;</sub>&radic;((&nu;&minus;2)/&nu;)</code>.</td><td>Normal (or t) returns; linear exposures; stable covariance; &mu;&asymp;0 over short horizons.</td><td>Fast, closed form, enables exact risk decomposition.</td><td>Normal tails are too thin; understates risk in crises; cannot capture non-linear payoffs.</td></tr>
<tr><td><b>Monte Carlo</b></td><td>Draw correlated shocks <code>z&middot;L&prime;</code> where <code>&Sigma; = LL&prime;</code> (Cholesky), revalue the portfolio, take the empirical quantile. Normal and multivariate-t versions.</td><td>Same covariance as parametric; the chosen shock distribution.</td><td>Flexible: fat tails, tail dependence and non-linear payoffs can be added.</td><td>Only as good as its inputs; sampling noise falls as 1/&radic;n; slower.</td></tr></tbody></table></div>
<h4>Horizon scaling</h4><p>Parametric and Monte Carlo 10-day figures scale 1-day risk by &radic;10, valid only if daily returns are independent with constant volatility. Volatility clustering makes this inaccurate in stressed markets, which is why historical 10-day risk uses real overlapping returns.</p></div>

<div class="card" id="m5"><h3>5. Expected Shortfall</h3>
<p><code>ES<sub>&alpha;</sub> = E[L | L &ge; VaR<sub>&alpha;</sub>]</code>: the average loss on the days VaR is breached.</p>
<ul><li><b>Historical / Monte Carlo:</b> mean of losses at or beyond the VaR quantile.</li>
<li><b>Normal closed form:</b> <code>ES = &sigma;&middot;&phi;(z<sub>&alpha;</sub>)/(1&minus;&alpha;)</code>.</li>
<li><b>Student-t closed form:</b> <code>ES = &sigma;&radic;((&nu;&minus;2)/&nu;) &middot; f<sub>t</sub>(q)(&nu;+q&sup2;)/((&nu;&minus;1)(1&minus;&alpha;))</code>.</li>
<li><b>Why it matters:</b> ES is <i>coherent</i> (sub-additive, so diversification never increases measured risk) and responds to tail severity. The ES/VaR ratio is a quick read on tail fatness: about 1.15 at 99% for a normal distribution, higher for fat-tailed data.</li></ul></div>

<div class="card" id="m6"><h3>6. Risk attribution</h3>
<p>VaR is positively homogeneous of degree one in the weights, so Euler&rsquo;s theorem splits it exactly across holdings:</p>
<ul><li><b>Marginal VaR:</b> <code>&part;VaR/&part;w<sub>i</sub> = z<sub>&alpha;</sub>(&Sigma;w)<sub>i</sub>/&sigma;<sub>p</sub></code></li>
<li><b>Component VaR:</b> <code>w<sub>i</sub> &times; Marginal VaR<sub>i</sub></code>; components sum to total parametric VaR (verified by unit test).</li>
<li><b>Risk/weight ratio:</b> share of risk divided by share of capital. Use it to find positions that dominate risk or diversify it.</li>
<li>A historical component-ES decomposition (mean asset contribution on tail days) also sums exactly to historical ES.</li></ul></div>

<div class="card" id="m7"><h3>7. Stress testing</h3>
<h4>Historical scenarios</h4><p>Five crisis windows (GFC 2008, 2013 taper tantrum, 2018 IL&amp;FS, COVID 2020, 2022 rate-hike cycle) are replayed on current weights using actual price changes over each window. Assets not yet listed are proxied by &beta; &times; Nifty return and flagged.</p>
<h4>Hypothetical scenarios and shock mapping</h4>
<table class="mt"><thead><tr><th>Risk factor</th><th>Mapping to asset return</th></tr></thead><tbody>
<tr><td>Equity shock</td><td><code>&beta;<sub>i</sub> &times; shock</code>, with &beta; estimated by regressing asset returns on the Nifty 50 (unconditional).</td></tr>
<tr><td>Interest-rate shock (+200bp)</td><td>Bond ETF: <code>&Delta;P/P &asymp; &minus;D&middot;&Delta;y + &frac12;C&middot;&Delta;y&sup2;</code> using modified duration D and convexity C set in the configuration.</td></tr>
<tr><td>INR depreciation</td><td>Gold ETF gains in line with its USD-priced exposure (<code>fx exposure &times; shock</code>).</td></tr>
<tr><td>Volatility spike (2&times;)</td><td>Covariance scaled by 4 (<code>&sigma;&times;2 &rArr; &Sigma;&times;4</code>) and parametric VaR recomputed. This row is a risk measure, not a price shock.</td></tr></tbody></table>
<p>Scenarios are deliberately transparent. Their value lies in documenting <i>how</i> each shock is mapped, because that judgement drives the result.</p></div>

<div class="card" id="m8"><h3>8. Backtesting</h3>
<p>For each day t the model forecasts VaR from data up to t&minus;1; the realised loss on day t is then compared with it (no look-ahead). Exceptions are days with loss &gt; VaR.</p>
<ul><li><b>Kupiec proportion-of-failures (unconditional coverage):</b> <code>LR<sub>uc</sub> = &minus;2ln[(1&minus;p)<sup>T&minus;x</sup>p<sup>x</sup>] + 2ln[(1&minus;x/T)<sup>T&minus;x</sup>(x/T)<sup>x</sup>]</code>, &chi;&sup2;(1), where p=1&minus;&alpha;, x=exceptions, T=days. Rejects both too many and too few exceptions.</li>
<li><b>Christoffersen independence:</b> a Markov test on transitions between exception and non-exception days; &chi;&sup2;(1). Detects clustering, a sign the model fails to adapt when volatility rises.</li>
<li><b>Conditional coverage:</b> the sum of the two LR statistics, &chi;&sup2;(2).</li>
<li><b>Basel traffic light:</b> exceptions in the last 250 days at 99%: green 0&ndash;4, yellow 5&ndash;9, red 10 or more (regulatory capital multiplier rises).</li></ul>
<h4>Interpreting results</h4><p>Too many exceptions means risk is understated; far too few means capital is held inefficiently. The usual pattern is that normal-based VaR passes in calm periods and fails in crises, EWMA reduces but does not eliminate this, and fat-tailed or historical methods behave more conservatively. Failing a test is a result to analyse, not hide.</p></div>

<div class="card" id="m9"><h3>9. Regulatory context: FRTB</h3>
<ul><li>Basel II.5 set market-risk capital using <b>99% 10-day VaR</b> (plus stressed VaR). The 2008 crisis exposed its blind spots: no tail-severity information and no sub-additivity.</li>
<li>The Fundamental Review of the Trading Book replaces it, in the internal-models approach, with <b>97.5% Expected Shortfall</b> calibrated to a period of stress.</li>
<li>Risk factors carry <b>liquidity horizons</b> from 10 to 120 days, so illiquid exposures attract more capital.</li>
<li>Desks must pass <b>P&amp;L attribution</b> and <b>backtesting</b> (99% and 97.5% VaR) to use internal models; otherwise the standardised approach applies.</li>
<li>Non-modellable risk factors receive a separate stressed capital charge.</li>
<li>For India, verify the current RBI implementation timeline against the latest circulars before relying on dates.</li></ul></div>

<div class="card" id="m10"><h3>10. Limitations and future work</h3>
<ul><li><b>Sample:</b> the history is limited by the youngest ETF, and the backtest contains essentially one major crisis, so tests have limited power.</li>
<li><b>Proxies:</b> bond and gold exposures are represented by ETFs; real books hold individual securities with different durations and credit spreads.</li>
<li><b>Linearity:</b> no options or other non-linear instruments; Greeks and full revaluation would be needed.</li>
<li><b>Static parameters:</b> constant betas and correlations, though both rise in crises; no credit-spread, basis or liquidity risk; &radic;h scaling.</li>
<li><b>Future work:</b> GARCH-filtered historical simulation, delta-gamma revaluation, expected-shortfall backtesting, reverse stress testing, liquidity-adjusted VaR.</li></ul></div>

<div class="card" id="m11"><h3>11. Glossary</h3>
<table class="mt"><tbody>
<tr><td><b>VaR</b></td><td>Loss threshold exceeded with probability 1&minus;confidence over a horizon.</td></tr>
<tr><td><b>ES / CVaR</b></td><td>Average loss given that VaR is exceeded.</td></tr>
<tr><td><b>Exception</b></td><td>A day on which the realised loss exceeds the VaR forecast.</td></tr>
<tr><td><b>EWMA</b></td><td>Exponentially weighted moving average; recent observations count more.</td></tr>
<tr><td><b>Component VaR</b></td><td>Portion of total VaR attributable to one position.</td></tr>
<tr><td><b>Beta</b></td><td>Sensitivity of an asset&rsquo;s return to the equity index.</td></tr>
<tr><td><b>Duration / convexity</b></td><td>First and second-order sensitivity of bond price to yield changes.</td></tr>
<tr><td><b>Fat tails</b></td><td>Extreme moves occurring more often than a normal distribution implies.</td></tr>
<tr><td><b>Lakh / crore</b></td><td>&#8377;1 lakh = 100,000; &#8377;1 crore = 10,000,000.</td></tr></tbody></table>
<div class="disc"><b>Disclaimer.</b> This dashboard is an educational risk-measurement project. All figures are model estimates based on historical data and stated assumptions; they are not forecasts, investment advice or regulatory capital calculations.</div></div>
</section>
<footer id="foot"></footer></main>
<script>
const D=__DATA__,$=s=>document.querySelector(s),M=D.meta;
const cr=v=>Math.abs(v)>=1e7?'&#8377;'+(v/1e7).toFixed(2)+' Cr':'&#8377;'+(v/1e5).toFixed(1)+' L';
const pc=(v,d=2)=>(v*100).toFixed(d)+'%',cs=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const COL={navy:'#2f6fb0',red:'#c0392b',grey:'#9aa5b1',grn:'#2e8b57',amb:'#d68910',teal:'#17a2b8'};
Chart.defaults.font.family='Inter,Segoe UI,system-ui,sans-serif';Chart.defaults.color=cs('--mut');Chart.defaults.borderColor=cs('--line');
$('#sub').textContent=`Notional \u20B9${(M.notional/1e7).toFixed(0)} crore \u00B7 ${M.start} \u2013 ${M.end} \u00B7 ${M.n_obs.toLocaleString()} daily observations \u00B7 VaR window ${M.window}d`;
M.notional_cr=(M.notional/1e7).toFixed(0);document.querySelectorAll('[data-m]').forEach(e=>e.textContent=e.dataset.m=='n_obs'?M.n_obs.toLocaleString():M[e.dataset.m]);$('#foot').textContent='Built with Python, NumPy, pandas, SciPy, SQLite. Risk estimates are model outputs, not forecasts of returns.';
D.findings.forEach(f=>$('#find').insertAdjacentHTML('beforeend',`<li>${f}</li>`));
// KPIs
const v99=D.var.find(r=>r.method=='Historical'&&r.alpha==.99&&r.horizon_days==1),worst=D.stress.filter(s=>s.pnl!=null).sort((a,b)=>a.pnl-b.pnl)[0];
[['1-day 99% VaR (hist.)',cr(v99.VaR)],['1-day 99% ES (hist.)',cr(v99.ES)],['Annual volatility',pc(D.kpi.ann_vol,1)],
['Sharpe ratio',D.kpi.sharpe.toFixed(2)],['Max drawdown',pc(D.kpi.max_drawdown,1)],['Worst stress',pc(worst.pct,1)]]
.forEach(([l,v])=>$('#kpis').insertAdjacentHTML('beforeend',`<div class="kpi"><small>${l}</small><b>${v}</b></div>`));
// tabs
const inited={};const inits={rk:initRisk,st:initStress,bt:initBt};
$('#tabs').addEventListener('click',e=>{const t=e.target.dataset.t;if(!t)return;
 document.querySelectorAll('.tabs button,.tab').forEach(x=>x.classList.remove('on'));e.target.classList.add('on');$('#'+t).classList.add('on');
 if(inits[t]&&!inited[t]){inited[t]=1;inits[t]()}});
const tbl=(el,head,rows)=>{$(el).innerHTML='<thead><tr>'+head.map(h=>`<th>${h}</th>`).join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(c=>`<td>${c}</td>`).join('')+'</tr>').join('')+'</tbody>'};
// ---- overview
let cVar;function renderVar(){const a=+$('#va').value,h=+$('#vh').value,rows=D.var.filter(r=>r.alpha==a&&r.horizon_days==h);
 tbl('#tVar',['Method','VaR','ES','VaR % notional'],rows.map(r=>[r.method,cr(r.VaR),cr(r.ES),pc(r.VaR_pct)]));
 const d={labels:rows.map(r=>r.method),datasets:[{label:'VaR',data:rows.map(r=>r.VaR/1e5),backgroundColor:COL.navy},{label:'ES',data:rows.map(r=>r.ES/1e5),backgroundColor:COL.red}]};
 if(cVar){cVar.data=d;cVar.update()}else cVar=new Chart($('#cVar'),{type:'bar',data:d,options:{maintainAspectRatio:false,scales:{y:{title:{display:true,text:'\u20B9 lakh'}},x:{ticks:{maxRotation:40,font:{size:10}}}}}})}
$('#va').onchange=$('#vh').onchange=renderVar;renderVar();
const line=(el,labels,sets,ytitle)=>new Chart($(el),{type:'line',data:{labels,datasets:sets.map(s=>({pointRadius:0,borderWidth:1.4,tension:0,...s}))},options:{maintainAspectRatio:false,interaction:{mode:'index',intersect:false},scales:{x:{ticks:{maxTicksLimit:8}},y:{title:{display:!!ytitle,text:ytitle}}}}});
line('#cVol',D.ts.d,[{label:'Rolling 63d',data:D.ts.roll,borderColor:COL.grey},{label:'EWMA',data:D.ts.ewma,borderColor:COL.red}],'% annualised');
line('#cCum',D.ts.d,[{label:'Portfolio',data:D.ts.cum,borderColor:COL.navy}]);
// ---- risk
function initRisk(){const c=D.corr;$('#cSub').textContent=`Last ${M.window} trading days`;
 const sh=s=>s.replace('.NS','');let h='<tr><td></td>'+c.labels.map(l=>`<td><b>${sh(l)}</b></td>`).join('')+'</tr>';
 c.z.forEach((row,i)=>{h+=`<tr><td><b>${sh(c.labels[i])}</b></td>`+row.map(v=>`<td style="background:${v>=0?`rgba(192,57,43,${v})`:`rgba(47,111,176,${-v})`};color:${Math.abs(v)>.55?'#fff':'inherit'}">${v.toFixed(2)}</td>`).join('')+'</tr>'});$('#tCorr').innerHTML=h;
 new Chart($('#cAttr'),{type:'bar',data:{labels:D.attr.map(a=>a.asset.replace('.NS','')),datasets:[{label:'Weight %',data:D.attr.map(a=>a.weight*100),backgroundColor:COL.grey},{label:'Share of VaR %',data:D.attr.map(a=>a.pct_contribution*100),backgroundColor:COL.navy}]},options:{maintainAspectRatio:false,scales:{x:{ticks:{maxRotation:45,font:{size:10}}}}}});
 tbl('#tAttr',['Asset','Weight','Component VaR','Share of VaR','Risk / weight'],D.attr.map(a=>[a.asset,pc(a.weight,1),cr(a.component_VaR),pc(a.pct_contribution,1),a.risk_to_weight_ratio.toFixed(2)]))}
// ---- stress
function initStress(){const s=D.stress.filter(x=>x.pnl!=null);
 new Chart($('#cStress'),{type:'bar',data:{labels:s.map(x=>x.scenario),datasets:[{data:s.map(x=>x.pnl/1e7),backgroundColor:s.map(x=>x.pnl<0?COL.red:COL.grn)}]},options:{indexAxis:'y',maintainAspectRatio:false,plugins:{legend:{display:false}},scales:{x:{title:{display:true,text:'\u20B9 crore'}},y:{ticks:{font:{size:10}}}}}});
 tbl('#tStress',['Scenario','Type','P&L','% of portfolio','Worst asset','Note'],D.stress.map(x=>[x.scenario,x.type,x.pnl==null?'n/a':cr(x.pnl),x.pct==null?'n/a':pc(x.pct),x.worst_asset||'',x.proxied?'proxied: '+x.proxied:(x.note||'')]))}
// ---- backtest
let cBt;function initBt(){const ms=[...new Set(D.bs.map(b=>b.method))];$('#bm').innerHTML=ms.map(m=>`<option>${m}</option>`).join('');
 $('#ba').onchange=()=>{renderBt();drawBt()};$('#bm').onchange=drawBt;renderBt();drawBt();
 const exp={};const rg=[...new Set(D.reg.map(r=>r.regime))];
 const a=D.reg.filter(r=>r.alpha==.99);tbl('#tReg',['Method (99%)',...rg],ms.map(m=>[m,...rg.map(g=>{const r=a.find(x=>x.method==m&&x.regime==g);if(!r)return'n/a';const k=Math.min(1,r.exception_rate/.05);
  return `<span style="display:inline-block;min-width:60px;padding:2px 8px;border-radius:5px;background:rgba(192,57,43,${r.exception_rate>.0125?k*.55:0})">${pc(r.exception_rate,1)}</span>`})]))}
function renderBt(){const a=+$('#ba').value;tbl('#tBt',['Method','Days','Expected','Actual','Rate','Kupiec p','Christoffersen p','Basel zone','Verdict'],
 D.bs.filter(b=>b.alpha==a).map(b=>[b.method,b.days,b.expected_exceptions.toFixed(1),b.exceptions,pc(b.exception_rate),b.kupiec_p.toFixed(3),b.christoffersen_p.toFixed(3),`<span class="badge ${b.basel_zone_last250}">${b.basel_zone_last250}</span>`,`<span class="badge ${b.verdict.toLowerCase()}">${b.verdict}</span>`]))}
function drawBt(){const k=$('#bm').value+'|'+$('#ba').value,s=D.bt[k];if(!s)return;const ex=new Array(s.d.length).fill(null);s.ex.forEach(i=>ex[i]=s.loss[i]);
 const sets=[{label:'Actual loss %',data:s.loss,borderColor:COL.grey,pointRadius:0,borderWidth:.8},{label:'VaR forecast %',data:s.var,borderColor:COL.navy,pointRadius:0,borderWidth:1.5},{label:'Exceptions',data:ex,type:'line',showLine:false,borderColor:COL.red,backgroundColor:COL.red,pointRadius:3.5}];
 if(cBt)cBt.destroy();cBt=new Chart($('#cBt'),{type:'line',data:{labels:s.d,datasets:sets},options:{maintainAspectRatio:false,interaction:{mode:'index',intersect:false},scales:{x:{ticks:{maxTicksLimit:8}},y:{title:{display:true,text:'% of portfolio'}}}}})}
</script></body></html>"""

if __name__ == "__main__":
    main()
