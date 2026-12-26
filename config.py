"""Central configuration: portfolio, paths, model parameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIG_DIR = REPORTS / "figures"
DB_PATH = ROOT / "data" / "risk.db"

START = "2007-01-01"      # long history so GFC/2013 stress windows have data
END = None                      # None = today
NOTIONAL = 100_000_000          # INR 10 crore
BENCHMARK = "^NSEI"             # Nifty 50: equity factor for betas / stress mapping
RISK_FREE = 0.065               # annual, for Sharpe (approx. Indian 10Y G-sec)

# ticker -> metadata. w = weight. Weights must sum to 1.
# cls: equity | bond | commodity.  duration/convexity: for bond rate shocks.
# fx_exposure: sensitivity to INR depreciation (gold is priced in USD -> +1).
# NOTE: verify tickers on Yahoo Finance; swap any that have no data.
ASSETS = {
    "RELIANCE.NS":   dict(cls="equity",    w=0.12),
    "HDFCBANK.NS":   dict(cls="equity",    w=0.12),
    "INFY.NS":       dict(cls="equity",    w=0.10),
    "TCS.NS":        dict(cls="equity",    w=0.10),
    "ITC.NS":        dict(cls="equity",    w=0.08),
    "LT.NS":         dict(cls="equity",    w=0.08),
    "NIFTYBEES.NS":  dict(cls="equity",    w=0.15),
    "GOLDBEES.NS":   dict(cls="commodity", w=0.07, fx_exposure=1.0),
    "LTGILTBEES.NS": dict(cls="bond",      w=0.18, duration=8.0, convexity=90.0),
}

ALPHAS = (0.95, 0.99)
HORIZONS = (1, 10)
TRADING_DAYS = 252
EWMA_LAMBDA = 0.94
WINDOW = 500            # estimation window for the reported VaR (days)
BACKTEST_WINDOW = 250   # window for rolling backtests (Basel-style 1y; lets short-history assets backtest 2020)
N_SIM = 100_000
T_DOF = 6               # Student-t degrees of freedom
SEED = 42

FRED_SERIES = {"US10Y": "DGS10", "US2Y": "DGS2"}

HIST_SCENARIOS = {
    "GFC 2008":            ("2008-09-12", "2008-10-27"),
    "Taper Tantrum 2013":  ("2013-05-22", "2013-08-28"),
    "IL&FS 2018":          ("2018-09-03", "2018-10-26"),
    "COVID crash 2020":    ("2020-02-14", "2020-03-23"),
    "Rate-hike cycle 2022": ("2022-01-03", "2022-06-17"),
}
HYP_SCENARIOS = {
    "Equity -20%":                        dict(equity=-0.20),
    "Rates +200bp":                       dict(rates_bp=200),
    "Equity -20% + Rates +200bp + INR -5%": dict(equity=-0.20, rates_bp=200, fx=0.05),
    "Volatility spike (2x vol)":          dict(vol_mult=2.0),
}
REGIMES = {
    "Calm 2021":      ("2021-01-01", "2021-12-31"),
    "Crisis 2020":    ("2020-02-15", "2020-06-30"),
    "High-rate 2022": ("2022-01-01", "2022-12-31"),
}
