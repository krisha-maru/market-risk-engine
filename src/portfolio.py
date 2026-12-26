"""Portfolio construction: weights, returns, P&L, performance statistics."""
import numpy as np
import pandas as pd
import config


class Portfolio:
    def __init__(self, returns: pd.DataFrame, weights: pd.Series, notional=config.NOTIONAL):
        weights = weights.reindex(returns.columns)
        if weights.isna().any():
            raise ValueError("Weights missing for: %s" % list(weights[weights.isna()].index))
        if not np.isclose(weights.sum(), 1.0):
            raise ValueError(f"Weights must sum to 1, got {weights.sum():.6f}")
        self.returns, self.weights, self.notional = returns, weights, notional

    @classmethod
    def from_config(cls, returns):
        w = pd.Series({k: v["w"] for k, v in config.ASSETS.items()})
        return cls(returns[w.index], w)

    @property
    def port_returns(self) -> pd.Series:
        return (self.returns @ self.weights).rename("portfolio")   # r_p = R w

    @property
    def pnl(self) -> pd.Series:
        return self.port_returns * self.notional

    @property
    def cumulative(self) -> pd.Series:
        return (1 + self.port_returns).cumprod()

    @property
    def drawdown(self) -> pd.Series:
        c = self.cumulative
        return c / c.cummax() - 1

    def stats(self, rf=config.RISK_FREE, td=config.TRADING_DAYS):
        r = self.port_returns
        ann_ret = (1 + r).prod() ** (td / len(r)) - 1
        ann_vol = r.std() * np.sqrt(td)
        return {
            "ann_return": ann_ret, "ann_vol": ann_vol,
            "sharpe": (ann_ret - rf) / ann_vol,
            "max_drawdown": self.drawdown.min(),
            "skew": r.skew(), "excess_kurtosis": r.kurt(),
            "worst_day": r.min(), "best_day": r.max(),
        }

    def asset_stats(self, td=config.TRADING_DAYS):
        R = self.returns
        return pd.DataFrame({"weight": self.weights, "ann_return": R.mean() * td,
                             "ann_vol": R.std() * np.sqrt(td)})
