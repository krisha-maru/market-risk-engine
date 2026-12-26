"""Risk attribution (Euler allocation). Components sum exactly to the total."""
import numpy as np
import pandas as pd
from scipy import stats


def parametric_attribution(w: pd.Series, cov: pd.DataFrame, alpha=0.99, notional=1.0):
    """Marginal VaR_i = z * (Sigma w)_i / sigma_p ; Component VaR_i = w_i * Marginal_i.
    Sum of components == parametric normal VaR (mu = 0)."""
    wv, C = w.values, cov.values
    sigma = np.sqrt(wv @ C @ wv)
    z = stats.norm.ppf(alpha)
    marginal = z * (C @ wv) / sigma
    comp = wv * marginal
    out = pd.DataFrame({
        "weight": wv,
        "marginal_VaR": marginal,       # per unit of weight
        "component_VaR": comp * notional,
        "pct_contribution": comp / comp.sum(),
    }, index=w.index)
    out["risk_to_weight_ratio"] = out["pct_contribution"] / out["weight"]
    return out


def historical_es_attribution(R: pd.DataFrame, w: pd.Series, alpha=0.99, notional=1.0):
    """Component ES_i = w_i * E[-r_i | portfolio loss >= VaR]. Sums exactly to historical ES."""
    port = R.values @ w.values
    var = -np.quantile(port, 1 - alpha)
    tail = -port >= var
    comp = w.values * (-R.values[tail]).mean(axis=0)
    out = pd.DataFrame({"weight": w.values, "component_ES": comp * notional,
                        "pct_contribution": comp / comp.sum()}, index=w.index)
    return out
