"""Expected Shortfall: ES_a = E[L | L >= VaR_a]. Coherent (sub-additive), tail-sensitive.
Thin wrappers so every ES estimator lives in one place."""
import numpy as np
from src.var_historical import hist_es
from src.var_parametric import parametric_es
from src.var_montecarlo import mc_var_es


def es_from_losses(losses, alpha=0.99):
    losses = np.asarray(losses)
    var = np.quantile(losses, alpha)
    return losses[losses >= var].mean()


__all__ = ["hist_es", "parametric_es", "mc_var_es", "es_from_losses"]
