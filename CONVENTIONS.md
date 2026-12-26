# Conventions (fixed for the whole project)

| Item | Choice |
|---|---|
| Currency | INR, notional ₹10 crore (config.NOTIONAL) |
| Returns | Simple daily returns r = P_t/P_{t-1} - 1 (they aggregate linearly across assets: r_p = w'r) |
| Weights | Fixed, rebalanced daily (constant-mix) |
| Sign | Losses are POSITIVE. VaR_a = -Q_{1-a}(P&L); ES_a = E[L | L >= VaR_a] |
| Confidence | 95% and 99% |
| Horizons | 1 day and 10 days |
| Annualisation | 252 trading days |
| Horizon scaling | sqrt(h) for parametric/MC (i.i.d. assumption); overlapping compounded h-day returns for historical |
| Mean | mu = 0 for VaR (standard for short horizons) unless stated |
| EWMA | lambda = 0.94, seeded with sample variance of first 30 obs |
| Backtest timing | VaR for day t uses data up to t-1 only (no look-ahead) |
| Calendar | Forward-fill up to 5 days, then drop rows with any missing asset (inner join) |
