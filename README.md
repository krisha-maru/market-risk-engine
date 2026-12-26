# Institutional Market Risk Measurement & Stress Testing Engine

**Live dashboard:** https://krisha-maru.github.io/market-risk-engine/

An institutional-style market risk system for a ₹10 crore Indian multi-asset portfolio (large-cap equities, a Nifty ETF, a gold ETF and a gilt ETF). It measures how much the portfolio could lose over 1 and 10 days at 95% and 99% confidence, shows which holdings drive that risk, applies historical and hypothetical stress scenarios, and tests whether the risk models are actually reliable.

> This project **measures risk; it does not predict returns.** The aim is to quantify the loss distribution, stress it, and validate the model against what really happened.

---

## Headline results

Sample: 11 May 2018 to 24 Dec 2026 (2,022 daily observations; start limited by the gilt ETF's listing date). Portfolio: 12.6% annual return, 13.5% volatility, Sharpe 0.45, maximum drawdown −27.8%, excess kurtosis 30.

**1-day risk on ₹10 crore (VaR window: last 500 days)**

| Method | 99% VaR | 99% ES | 95% VaR |
|---|---|---|---|
| Historical simulation | ₹16.7 L (1.67%) | ₹21.8 L | ₹11.7 L |
| Parametric, normal | ₹16.6 L | ₹19.1 L | ₹11.8 L |
| Parametric, EWMA (λ = 0.94) | ₹16.1 L | ₹18.5 L | ₹11.4 L |
| Parametric, Student-t (ν = 6) | ₹18.4 L | ₹23.6 L | ₹11.4 L |
| Monte Carlo, normal | ₹16.6 L | ₹19.0 L | ₹11.7 L |
| Monte Carlo, Student-t | ₹18.3 L | ₹23.5 L | ₹11.3 L |

**99% VaR backtest** (1,771 out-of-sample days, 17.7 exceptions expected)

| Method | Exceptions | Kupiec p | Christoffersen p | Verdict |
|---|---|---|---|---|
| Historical | 24 | 0.154 | 0.417 | Pass |
| Parametric, normal | 33 | 0.001 | 0.646 | **Fail** |
| Parametric, EWMA | 33 | 0.001 | 0.646 | **Fail** |
| Parametric, Student-t | 21 | 0.445 | 0.478 | Pass |
| Monte Carlo (Student-t) | 21 | 0.445 | 0.478 | Pass |

**Stress tests (P&L on current weights)**

| Scenario | P&L | % of portfolio |
|---|---|---|
| COVID crash (Feb–Mar 2020) | −₹2.58 crore | −25.8% |
| GFC 2008 (partly proxied) | −₹2.55 crore | −25.5% |
| Equity −20%, rates +200bp, INR −5% | −₹1.64 crore | −16.4% |
| Equity −20% | −₹1.42 crore | −14.2% |
| IL&FS 2018 | −₹0.78 crore | −7.8% |
| Rate-hike cycle 2022 | −₹0.76 crore | −7.6% |
| Rates +200bp (gilt ETF only) | −₹0.26 crore | −2.6% |

---

## Key findings

**1. Normal-distribution VaR underestimates tail risk.**
*Finding:* At 99%, normal parametric VaR was breached 33 times against 17.7 expected and was rejected by the Kupiec test (p = 0.001). In the March 2020 crisis regime it was breached on 7.9% of days instead of 1%.
*Why:* Portfolio returns have an excess kurtosis of about 30, far from the normal distribution's 0. Volatility also clusters, so losses arrive in bunches.
*Implication:* Fat-tailed models (Student-t, Monte Carlo with t shocks) passed at 99%. The ES/VaR ratio shows the same thing: 1.15 for the normal model, about 1.28 for Student-t and 1.31 for historical.

**2. Faster volatility estimation is not enough.**
*Finding:* EWMA failed at 99% with the same exception count as plain parametric VaR (33), though at 95% it was the only method to pass both tests cleanly (Christoffersen p = 0.72).
*Why:* EWMA fixes how quickly volatility updates, but still assumes normal tails.
*Implication:* Combining EWMA volatility with fat-tailed shocks (for example GARCH-filtered historical simulation) is the natural next model.

**3. Historical simulation is reliable but slow.**
*Finding:* It passed overall, but in calm 2021 its average VaR (₹25.6 L) was about 60% above EWMA's (₹15.9 L) because the 2020 crash was still in its window.
*Implication:* Safe, but capital-inefficient after a crisis has passed.

**4. Every backward-looking model fails at the start of a crash.**
*Finding:* In the 2020 regime, exception rates were between 4.5% and 7.9% for every method.
*Implication:* This is the case for stress testing and Expected Shortfall alongside VaR. Crisis scenario losses were many times 1-day VaR: the COVID replay (₹2.58 crore) is about 15× the 1-day 99% VaR and also exceeds the 10-day 99% ES.

**5. Risk is more concentrated than capital.**
*Finding:* Equities are 75% of capital but about 94% of parametric VaR. Infosys and TCS together are 20% of capital but about 32% of risk. The gilt ETF is 18% of capital and about 1.6% of risk.
*Implication:* The equity sleeve is poorly diversified internally; ITC is the only equity with a risk/weight ratio below 1.

---

## Dashboard and figures

The [live dashboard](https://krisha-maru.github.io/market-risk-engine/) has five tabs: VaR & ES comparison, correlation and risk contribution, stress testing, backtesting centre, and a full methodology and glossary.

| | |
|---|---|
| ![Rolling vs EWMA volatility](reports/figures/volatility.png) | ![Weight vs risk contribution](reports/figures/risk_contribution.png) |
| ![Parametric 99% backtest](reports/figures/backtest_parametric_99.png) | ![Historical stress scenarios](reports/figures/historical_stress.png) |

---

## What is implemented

| Module | File | Contents |
|---|---|---|
| Data collection and cleaning | `src/data_loader.py` | Yahoo Finance prices, FRED and RBI-CSV loaders, calendar alignment, automatic repair of vendor price glitches (reverting jumps, unadjusted splits), synthetic test data |
| Storage | `src/db.py` | SQLite tables for prices, returns, weights, VaR, attribution, stress and backtest results |
| Portfolio | `src/portfolio.py` | Weights, returns, P&L, Sharpe, drawdown |
| Volatility and correlation | `src/volatility.py` | Rolling volatility, EWMA variance and covariance, positive-semi-definite check |
| Historical VaR | `src/var_historical.py` | Empirical quantile, overlapping 10-day returns |
| Parametric VaR | `src/var_parametric.py` | Variance-covariance, normal and Student-t |
| Monte Carlo VaR | `src/var_montecarlo.py` | Cholesky-correlated shocks, normal and multivariate t, convergence study |
| Expected Shortfall | `src/expected_shortfall.py` | Historical, normal closed form, Student-t closed form, Monte Carlo |
| Risk attribution | `src/attribution.py` | Marginal and component VaR (Euler), historical component ES |
| Stress testing | `src/stress.py` | Five historical windows, equity, rate, FX and volatility shocks |
| Backtesting | `src/backtest.py` | Rolling forecasts, Kupiec, Christoffersen, Basel traffic light |
| Outputs | `run_pipeline.py`, `build_dashboard.py`, `app/streamlit_app.py` | Report tables, charts, static HTML dashboard, Streamlit app |

---

## Methodology in brief

Losses are positive. Simple daily returns are used because they aggregate linearly across assets.

- **Value at Risk:** `VaR(α) = −Q(1−α)(P&L)`
- **Expected Shortfall:** `ES(α) = E[ L | L ≥ VaR(α) ]`
- **Portfolio variance:** `σp² = wᵀ Σ w`
- **EWMA:** `σt² = λ σ²t−1 + (1−λ) r²t−1`, with λ = 0.94, seeded with the variance of the first 30 observations
- **Normal ES:** `σ · φ(zα) / (1 − α)`
- **Euler attribution:** component VaR = `wi · zα (Σw)i / σp`; components sum exactly to total VaR
- **Bond shock:** `ΔP/P ≈ −D·Δy + ½·C·Δy²`
- **Kupiec test:** likelihood ratio on the exception count, χ²(1). **Christoffersen test:** independence of exceptions, χ²(1)
- **Basel traffic light:** exceptions in the last 250 days at 99% are green (0–4), yellow (5–9) or red (10+)

Backtest forecasts for day *t* use only data up to day *t−1* (no look-ahead). The VaR table uses a 500-day window; the backtest uses a 250-day window so the 2020 crisis falls inside the test period. Full assumptions, strengths and weaknesses of each method are on the dashboard's Methodology tab.

---

## Regulatory context (FRTB)

Basel II.5 set market-risk capital using 99% 10-day VaR. The Fundamental Review of the Trading Book replaces it, for internal models, with 97.5% Expected Shortfall, with liquidity horizons of 10 to 120 days by risk factor, desk-level P&L attribution and backtesting requirements. ES is preferred because it is sub-additive (coherent) and measures tail severity rather than only a threshold. The findings above illustrate the motivation: VaR said nothing about how large crisis losses could be. Check current RBI circulars for the implementation timeline in India before relying on specific dates.

---

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python run_pipeline.py             # download, clean, model, backtest (--synthetic for offline test data)
python build_dashboard.py          # writes reports/dashboard.html
python -m pytest -q                # 17 unit tests
streamlit run app/streamlit_app.py
```

**Tests** verify, among other things: all three VaR methods converge to the analytical value on simulated data with a known covariance; normal ES matches its closed form; ES ≥ VaR; component VaRs sum to total VaR; EWMA matches a hand calculation; Kupiec and Christoffersen behave correctly on known exception patterns; backtest forecasts have no look-ahead; and the price-glitch repair works.

---

## Limitations

- **Single crisis episode.** The sample is limited by the gilt ETF's history, so the backtest contains essentially one major crisis. Treat conclusions as indicative, not definitive.
- **Fixed Student-t parameter.** ν = 6 is assumed, not estimated, and implies much lighter tails than the data's kurtosis of 30. The Monte Carlo backtest also uses t shocks, so it matches parametric-t by construction and is not an independent confirmation.
- **Multiple testing.** Twenty backtests were run, so a few borderline rejections (p between 0.01 and 0.05) are expected by chance. The p = 0.001 rejections are robust.
- **Stress proxies.** Assets that did not exist in older windows (gold and gilt ETFs in 2008 and 2013) are proxied by beta × Nifty return; the 2013 result in particular should not be over-interpreted.
- **Model simplifications.** Constant betas and correlations (both rise in crises); no options or other non-linear payoffs; no credit, basis or liquidity risk; √h scaling assumes i.i.d. returns; ETFs stand in for individual bonds and gold.

## Future work

GARCH-filtered historical simulation, estimating the Student-t degrees of freedom by maximum likelihood, expected-shortfall backtesting, delta-gamma options revaluation, reverse stress testing, and liquidity-adjusted VaR.

---

*Built with Python, NumPy, pandas, SciPy, statsmodels, matplotlib, SQLite and Streamlit. All figures are model estimates from historical data, for educational purposes; they are not investment advice or regulatory capital calculations.*
