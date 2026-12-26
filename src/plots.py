"""Matplotlib charts (saved to reports/figures; also used by Streamlit)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import config


def _save(fig, name):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = config.FIG_DIR / f"{name}.png"
    fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig)
    return p


def plot_performance(port):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    port.cumulative.plot(ax=ax[0], title="Cumulative growth of 1")
    ax[1].hist(port.port_returns, bins=80, color="steelblue")
    ax[1].set_title("Daily portfolio return distribution")
    return _save(fig, "performance")


def plot_vol(r, roll, ewma):
    fig, ax = plt.subplots(figsize=(11, 4))
    roll.plot(ax=ax, label="Rolling 63d", alpha=.8); ewma.plot(ax=ax, label="EWMA λ=0.94")
    ax.set_title("Annualised portfolio volatility: rolling vs EWMA"); ax.legend()
    return _save(fig, "volatility")


def plot_corr(corr):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90); ax.set_yticklabels(corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im); ax.set_title("Correlation matrix")
    return _save(fig, "correlation")


def plot_attribution(attr):
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(attr)); wd = .4
    ax.bar(x - wd/2, attr["weight"] * 100, wd, label="Weight %")
    ax.bar(x + wd/2, attr["pct_contribution"] * 100, wd, label="Risk contribution %")
    ax.set_xticks(x); ax.set_xticklabels(attr.index, rotation=45, ha="right")
    ax.set_title("Weight vs contribution to VaR"); ax.legend()
    return _save(fig, "risk_contribution")


def plot_stress(tbl, name):
    fig, ax = plt.subplots(figsize=(9, 3.5))
    t = tbl["pnl"].dropna() / 1e7
    t.plot.barh(ax=ax, color="firebrick"); ax.set_xlabel("P&L (₹ crore)")
    ax.set_title(name)
    return _save(fig, name.lower().replace(" ", "_"))


def plot_backtest(bt, title, fname=None):
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(bt.index, -bt["ret"] * 100, lw=.6, color="grey", label="Actual loss %")
    ax.plot(bt.index, bt["var"] * 100, color="navy", lw=1, label="VaR forecast %")
    ex = bt[bt["exception"] == 1]
    ax.scatter(ex.index, -ex["ret"] * 100, color="red", s=14, zorder=3, label="Exceptions")
    ax.set_title(title); ax.legend()
    return _save(fig, fname or "backtest")
