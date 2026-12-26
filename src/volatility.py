"""Volatility, covariance and correlation modelling."""
import numpy as np
import pandas as pd
import config


def rolling_vol(r: pd.Series, window=21, td=config.TRADING_DAYS):
    return r.rolling(window).std() * np.sqrt(td)


def ewma_variance_series(r, lam=config.EWMA_LAMBDA, init_n=30):
    """sigma2_t = lam*sigma2_{t-1} + (1-lam)*r_{t-1}^2  (forecast for day t uses info to t-1).
    Initialised with the sample variance of the first `init_n` observations."""
    x = np.asarray(r, dtype=float)
    s2 = np.empty(len(x))
    s2[0] = np.var(x[:init_n], ddof=1)
    for t in range(1, len(x)):
        s2[t] = lam * s2[t - 1] + (1 - lam) * x[t - 1] ** 2
    out = pd.Series(s2, index=getattr(r, "index", None), name="ewma_var")
    return out


def ewma_vol(r, lam=config.EWMA_LAMBDA, td=config.TRADING_DAYS):
    return np.sqrt(ewma_variance_series(r, lam)) * np.sqrt(td)


def ewma_cov_series(R, lam=config.EWMA_LAMBDA, init_n=30):
    """EWMA covariance forecasts. Returns array (n+1, k, k): element t is the forecast
    for day t using data to t-1; element n is the forecast for the next, unseen day."""
    X = np.asarray(R, dtype=float)
    n, k = X.shape
    out = np.empty((n + 1, k, k))
    S = np.cov(X[:init_n].T)
    out[0] = S
    for t in range(1, n + 1):
        S = lam * S + (1 - lam) * np.outer(X[t - 1], X[t - 1])
        out[t] = S
    return out


def cov_matrix(R: pd.DataFrame, window=None):
    X = R.iloc[-window:] if window else R
    return X.cov()


def corr_matrix(R: pd.DataFrame, window=None):
    X = R.iloc[-window:] if window else R
    return X.corr()


def is_psd(C, tol=1e-10):
    return bool(np.all(np.linalg.eigvalsh(np.asarray(C)) >= -tol))


def nearest_psd(C, eps=1e-12):
    """Clip negative eigenvalues (needed before Cholesky if C is not PD)."""
    C = np.asarray(C, dtype=float)
    C = (C + C.T) / 2
    vals, vecs = np.linalg.eigh(C)
    return (vecs * np.clip(vals, eps, None)) @ vecs.T


def garch_vol(r, td=config.TRADING_DAYS):
    """Optional GARCH(1,1) conditional vol (requires `arch`). Returns annualised Series."""
    from arch import arch_model
    res = arch_model(r * 100, vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    return res.conditional_volatility / 100 * np.sqrt(td)
