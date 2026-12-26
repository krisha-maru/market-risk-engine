"""Variance-covariance VaR. Assumes linear exposures, stable covariance and
(normal or Student-t) returns. sigma_p^2 = w' Sigma w."""
import numpy as np
from scipy import stats


def portfolio_sigma(w, cov):
    w, cov = np.asarray(w), np.asarray(cov)
    return float(np.sqrt(w @ cov @ w))


def _tail_factor(alpha, dist, nu):
    """Quantile of a unit-variance standardised distribution."""
    if dist == "normal":
        return stats.norm.ppf(alpha)
    return stats.t.ppf(alpha, nu) * np.sqrt((nu - 2) / nu)


def parametric_var(w, cov, alpha=0.99, horizon=1, notional=1.0, mu=None,
                   dist="normal", nu=6):
    """VaR = notional * ( -mu_h + z_a * sigma_p * sqrt(h) ). mu defaults to 0."""
    sigma = portfolio_sigma(w, cov) * np.sqrt(horizon)
    m = 0.0 if mu is None else float(np.asarray(w) @ np.asarray(mu)) * horizon
    return notional * (-m + _tail_factor(alpha, dist, nu) * sigma)


def parametric_es(w, cov, alpha=0.99, horizon=1, notional=1.0, mu=None,
                  dist="normal", nu=6):
    """Normal: ES = sigma*phi(z)/(1-a).  Student-t (variance-matched):
    ES = sigma*sqrt((nu-2)/nu) * f_t(q)*(nu+q^2)/((nu-1)(1-a))."""
    sigma = portfolio_sigma(w, cov) * np.sqrt(horizon)
    m = 0.0 if mu is None else float(np.asarray(w) @ np.asarray(mu)) * horizon
    if dist == "normal":
        k = stats.norm.pdf(stats.norm.ppf(alpha)) / (1 - alpha)
    else:
        q = stats.t.ppf(alpha, nu)
        k = np.sqrt((nu - 2) / nu) * stats.t.pdf(q, nu) * (nu + q**2) / ((nu - 1) * (1 - alpha))
    return notional * (-m + k * sigma)
