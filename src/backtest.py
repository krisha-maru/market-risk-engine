"""VaR backtesting: rolling out-of-sample forecasts, Kupiec POF, Christoffersen
independence, Basel traffic light. VaR for day t uses data up to t-1 only."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy
import config
from src.volatility import ewma_cov_series
from src.var_montecarlo import mc_var_es

METHODS = ["historical", "parametric", "parametric_t", "ewma", "monte_carlo"]


def rolling_var_forecasts(R: pd.DataFrame, w, alpha=0.99, method="historical",
                          window=config.BACKTEST_WINDOW, lam=config.EWMA_LAMBDA,
                          n_sim=5000, nu=config.T_DOF, seed=1):
    """Returns DataFrame[ret, var, exception] (fractions of notional), indexed by date t."""
    X, w = R.values, np.asarray(w)
    n = len(X)
    port = X @ w
    var = np.full(n, np.nan)
    z_n = stats.norm.ppf(alpha)
    z_t = stats.t.ppf(alpha, nu) * np.sqrt((nu - 2) / nu)
    covs = ewma_cov_series(X, lam) if method == "ewma" else None
    for t in range(window, n):
        if method == "historical":
            var[t] = -np.quantile(port[t - window:t], 1 - alpha)
        elif method in ("parametric", "parametric_t"):
            C = np.cov(X[t - window:t].T)
            var[t] = (z_n if method == "parametric" else z_t) * np.sqrt(w @ C @ w)
        elif method == "ewma":
            var[t] = z_n * np.sqrt(w @ covs[t] @ w)          # covs[t] uses data to t-1
        elif method == "monte_carlo":
            C = np.cov(X[t - window:t].T)
            var[t] = mc_var_es(w, C, alpha, 1, 1.0, n_sim, "t", nu, seed)[0]
        else:
            raise ValueError(method)
    out = pd.DataFrame({"ret": port, "var": var}, index=R.index).dropna()
    out["exception"] = (-out["ret"] > out["var"]).astype(int)
    return out


def _ll(n_ok, n_bad, p):
    return xlogy(n_ok, 1 - p) + xlogy(n_bad, p)


def kupiec_pof(exceptions, alpha):
    """H0: exception probability = 1-alpha. LR ~ chi2(1)."""
    e = np.asarray(exceptions)
    T, x, p = len(e), int(e.sum()), 1 - alpha
    lr = -2 * (_ll(T - x, x, p) - _ll(T - x, x, x / T))
    return float(lr), float(1 - stats.chi2.cdf(lr, 1))


def christoffersen_independence(exceptions):
    """H0: exceptions are serially independent (no clustering). LR ~ chi2(1)."""
    e = np.asarray(exceptions).astype(int)
    a, b = e[:-1], e[1:]
    n00 = int(((a == 0) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum()); n11 = int(((a == 1) & (b == 1)).sum())
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll0 = _ll(n00 + n10, n01 + n11, pi)
    ll1 = _ll(n00, n01, pi01) + _ll(n10, n11, pi11)
    lr = max(0.0, -2 * (ll0 - ll1))
    return float(lr), float(1 - stats.chi2.cdf(lr, 1))


def basel_zone(exceptions, alpha=0.99):
    """Basel traffic light on the last 250 days (defined for 99% VaR)."""
    if abs(alpha - 0.99) > 1e-9:
        return "n/a"
    x = int(np.asarray(exceptions)[-250:].sum())
    return "green" if x <= 4 else "yellow" if x <= 9 else "red"


def summarize(bt: pd.DataFrame, alpha):
    e = bt["exception"].values
    T, x = len(e), int(e.sum())
    lr_uc, p_uc = kupiec_pof(e, alpha)
    lr_ind, p_ind = christoffersen_independence(e)
    lr_cc = lr_uc + lr_ind
    return {
        "days": T, "expected_exceptions": T * (1 - alpha), "exceptions": x,
        "exception_rate": x / T, "kupiec_LR": lr_uc, "kupiec_p": p_uc,
        "christoffersen_LR": lr_ind, "christoffersen_p": p_ind,
        "cond_coverage_p": float(1 - stats.chi2.cdf(lr_cc, 2)),
        "basel_zone_last250": basel_zone(e, alpha),
        "avg_var_pct": bt["var"].mean(),
        "verdict": "PASS" if (p_uc > 0.05 and p_ind > 0.05) else "FAIL",
    }
