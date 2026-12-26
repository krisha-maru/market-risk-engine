"""Historical-simulation VaR. No distributional assumption; assumes the past window
is representative of the future. Slow to react to regime changes."""
import numpy as np
import pandas as pd


def horizon_returns(port_ret: pd.Series, horizon=1):
    """Overlapping compounded h-day returns."""
    if horizon == 1:
        return port_ret
    return ((1 + port_ret).rolling(horizon).apply(np.prod, raw=True) - 1).dropna()


def hist_var(port_ret, alpha=0.99, horizon=1, notional=1.0, window=None):
    """VaR_a = -Q_{1-a}(P&L), positive number = loss."""
    r = horizon_returns(pd.Series(port_ret), horizon)
    if window:
        r = r.iloc[-window:]
    return -np.quantile(r.values, 1 - alpha) * notional


def hist_es(port_ret, alpha=0.99, horizon=1, notional=1.0, window=None):
    """ES_a = mean of losses >= VaR_a."""
    r = horizon_returns(pd.Series(port_ret), horizon)
    if window:
        r = r.iloc[-window:]
    losses = -r.values
    var = -np.quantile(r.values, 1 - alpha)
    return losses[losses >= var].mean() * notional
