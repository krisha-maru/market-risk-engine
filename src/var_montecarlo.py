"""Monte Carlo VaR/ES: correlated shocks via Cholesky of the covariance matrix."""
import numpy as np
from src.volatility import nearest_psd


def simulate_returns(cov, n=100_000, mu=None, dist="normal", nu=6, seed=42):
    """Draw n correlated return vectors. dist='t' gives a multivariate Student-t scaled
    to the same covariance (fat tails + tail dependence)."""
    rng = np.random.default_rng(seed)
    cov = nearest_psd(cov) + 1e-14 * np.eye(len(cov))
    L = np.linalg.cholesky(cov)
    z = rng.standard_normal((n, cov.shape[0]))
    if dist == "t":
        z = z * np.sqrt((nu - 2) / rng.chisquare(nu, size=(n, 1)))
    sims = z @ L.T
    return sims + (0 if mu is None else np.asarray(mu))


def mc_var_es(w, cov, alpha=0.99, horizon=1, notional=1.0, n=100_000,
              dist="normal", nu=6, seed=42, mu=None):
    """Returns (VaR, ES) in currency. Horizon handled by sqrt-time scaling of covariance."""
    mu_h = None if mu is None else np.asarray(mu) * horizon
    sims = simulate_returns(np.asarray(cov) * horizon, n, mu_h, dist, nu, seed)
    losses = -(sims @ np.asarray(w))
    var = np.quantile(losses, alpha)
    es = losses[losses >= var].mean()
    return var * notional, es * notional


def convergence(w, cov, alpha=0.99, sizes=(1_000, 5_000, 10_000, 50_000, 100_000, 500_000),
                seed=42):
    import pandas as pd
    rows = [(n, mc_var_es(w, cov, alpha, 1, 1.0, n, seed=seed)[0]) for n in sizes]
    return pd.DataFrame(rows, columns=["n_sims", "VaR"]).set_index("n_sims")
