# Institutional Market Risk Measurement & Stress Testing Engine

**Live dashboard:** https://krisha-maru.github.io/market-risk-engine/


Measures how much an INR 10 crore multi-asset portfolio (Indian equities, ETFs, gold, gilt ETF)
could lose under normal and extreme conditions: VaR (3 methods), Expected Shortfall, EWMA volatility,
risk attribution, stress tests, and statistical backtesting.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py --synthetic     # offline smoke test
python run_pipeline.py                 # live Yahoo Finance data (cached to data/raw)
python run_pipeline.py --cached        # re-run on cached data
python run_pipeline.py --fred          # also pull US10Y/US2Y from FRED
pytest -q                              # 16 unit tests
streamlit run app/streamlit_app.py
python build_dashboard.py              # standalone HTML dashboard -> reports/dashboard.html
```

## Module map
| File | Role |
|---|---|
| `config.py` | portfolio, weights, bond duration/convexity, scenarios, parameters |
| `src/data_loader.py` | Yahoo/FRED/RBI-CSV loaders, cleaning, synthetic data |
| `src/db.py` | SQLite tables: prices, returns, portfolio_weights, var_results, risk_attribution, stress_results, backtest_series, backtest_summary, regime_comparison |
| `src/portfolio.py` | weights, returns, P&L, Sharpe, drawdown |
| `src/volatility.py` | rolling vol, EWMA variance and covariance, PSD check, GARCH (optional) |
| `src/var_historical.py` / `var_parametric.py` / `var_montecarlo.py` | the three VaR engines (+ ES, Student-t variants) |
| `src/expected_shortfall.py` | ES estimators in one place |
| `src/attribution.py` | marginal/component VaR (Euler), historical component ES |
| `src/stress.py` | historical replay + hypothetical shocks |
| `src/backtest.py` | rolling forecasts, Kupiec, Christoffersen, Basel traffic light |
| `src/plots.py` | report figures |
| `app/streamlit_app.py` | 4-tab interactive dashboard |
| `build_dashboard.py` | generates a standalone, shareable `reports/dashboard.html` from the database (host free on GitHub Pages) |

## Assumptions (state these in interviews)
- **Historical**: past window is representative; no distribution assumed; slow to adapt.
- **Parametric**: returns normal (or variance-matched Student-t), exposures linear, covariance stable, mu = 0.
- **Monte Carlo**: same covariance as parametric; Student-t option adds fat tails and tail dependence.
- **sqrt(h) scaling** assumes i.i.d. returns; historical 10-day uses overlapping compounded returns.
- **Bond shocks**: duration-convexity approximation. **Equity shocks**: beta to Nifty (unconditional).
- **Limitations**: no liquidity horizons, no options Greeks, no credit spreads, constant betas,
  ETF proxies for bonds/gold, daily rebalanced constant-mix portfolio.

## Regulatory note (FRTB)
Basel II.5 used 99% 10-day VaR. FRTB (Basel III market-risk framework) moves the internal-models approach
to **97.5% Expected Shortfall** with liquidity horizons of 10-120 days by risk-factor class, desk-level
P&L attribution and backtesting tests, and a non-modellable risk-factor charge. ES is preferred because it
is sub-additive (coherent) and measures tail severity, not just a threshold. **Check RBI circulars for the
current Indian implementation timeline before quoting dates.**

## Example SQL
```sql
-- exceptions by year (see db.EXCEPTIONS_BY_YEAR_SQL)
SELECT method, alpha, substr(date,1,4) AS year, SUM(exception) AS exceptions, COUNT(*) AS days
FROM backtest_series GROUP BY method, alpha, year;
```

## Results
Run the pipeline, then paste figures from `reports/figures/` and tables from `reports/*.csv` here.
Write up honestly where models fail backtests and why (e.g. clustered exceptions in crises).
