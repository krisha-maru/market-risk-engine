"""Data collection and cleaning: Yahoo Finance, FRED, RBI CSV, synthetic fallback."""
import numpy as np
import pandas as pd
import config


# ---------------------------------------------------------------- collection
def download_prices(tickers, start=config.START, end=config.END, cache=True):
    """Adjusted close prices from Yahoo Finance. Caches raw data to data/raw."""
    import yfinance as yf
    tickers = list(tickers)
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(tickers[0])
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    raw.index.name = "date"
    if cache:
        raw.to_csv(config.DATA_RAW / "prices_raw.csv")
    return raw


def load_cached_prices():
    return pd.read_csv(config.DATA_RAW / "prices_raw.csv", index_col=0, parse_dates=True)


def load_fred(series_ids=None, start=config.START):
    """Macro series from FRED's public CSV endpoint (no API key needed)."""
    series_ids = series_ids or config.FRED_SERIES
    out = {}
    for name, sid in series_ids.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        s = pd.read_csv(url, index_col=0, parse_dates=True).iloc[:, 0]
        out[name] = pd.to_numeric(s, errors="coerce")
    df = pd.DataFrame(out).loc[start:]
    df.index.name = "date"
    return df


def load_rbi_csv(path, date_col="Date", value_col="Value", name="IN10Y"):
    """RBI DBIE has no stable public API: export the series to CSV and load it here
    (e.g. 10Y G-sec yield, repo rate)."""
    df = pd.read_csv(path, parse_dates=[date_col], dayfirst=True)
    s = pd.to_numeric(df[value_col], errors="coerce")
    return pd.Series(s.values, index=df[date_col], name=name).sort_index().dropna()


def synthetic_prices(tickers, n_days=3200, seed=7, start="2014-01-01"):
    """Offline test data: one-factor market with GARCH(1,1) t-shocks, a COVID-like
    vol burst (2020) and a rate-hike-like regime (2022). Includes the benchmark column."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n_days, name="date")
    a, b, base = 0.09, 0.89, 0.009
    omega = (1 - a - b) * base**2
    nu = 5
    z = rng.standard_t(nu, n_days) * np.sqrt((nu - 2) / nu)
    s2, m = np.empty(n_days), np.empty(n_days)
    s2[0] = base**2
    for t in range(n_days):
        if t > 0:
            s2[t] = omega + a * m[t - 1] ** 2 + b * s2[t - 1]
        m[t] = np.sqrt(s2[t]) * z[t]
    mult = np.ones(n_days)
    mult[(idx >= "2020-02-21") & (idx <= "2020-04-30")] = 3.5
    mult[(idx >= "2022-01-01") & (idx <= "2022-12-31")] = 1.5
    m = m * mult
    cols, rets = [], []
    for tk in tickers:
        meta = config.ASSETS.get(tk, {})
        cls = meta.get("cls", "equity")
        beta, idio = {"equity": (rng.uniform(0.7, 1.2), 0.010),
                      "bond": (-0.03, 0.0025),
                      "commodity": (0.02, 0.009)}[cls]
        e = rng.standard_t(nu, n_days) * np.sqrt((nu - 2) / nu) * idio * np.sqrt(mult)
        rets.append(beta * m + e + 0.0003)
        cols.append(tk)
    cols.append(config.BENCHMARK)
    rets.append(m + 0.0003)
    R = np.column_stack(rets)
    return pd.DataFrame(100 * np.cumprod(1 + R, axis=0), index=idx, columns=cols)


# ------------------------------------------------------------------ cleaning

# ------------------------------------------------------------ glitch repair
_SPLIT_FACTORS = (2, 3, 4, 5, 10, 20, 25, 50, 100)


def repair_glitches(prices, max_abs_ret=0.25, max_gap=5, tol=0.15):
    """Fix bad vendor prices (e.g. Yahoo split-adjustment glitches).
    1. Reverting glitch: a jump > max_abs_ret that is reversed within max_gap days
       (net log-move < tol) -> the bad prices in between are set to NaN (then ffilled).
    2. Unadjusted split: a lone jump whose ratio is ~1/f or ~f for a round f ->
       history before the jump is rescaled by the ratio.
    Returns (repaired_prices, log_of_actions). Anything else is only logged."""
    p = prices.copy()
    actions = []
    for c in p.columns:
        s = p[c].copy()
        ret = s.pct_change(fill_method=None)
        pos = [i for i in range(1, len(s)) if abs(ret.iloc[i]) > max_abs_ret]
        used = set()
        for k, i in enumerate(pos):
            if i in used:
                continue
            partner = None
            for j in pos[k + 1:]:
                if j - i > max_gap:
                    break
                net = np.log1p(ret.iloc[i:j + 1]).sum()
                if abs(net) < tol:
                    partner = j
                    break
            if partner is not None:
                s.iloc[i:partner] = np.nan
                used.update(x for x in pos if i <= x <= partner)
                actions.append(f"{c}: reverting glitch {s.index[i].date()}..{s.index[partner].date()} -> set NaN")
                continue
            ratio = s.iloc[i] / s.iloc[i - 1]
            if any(abs(ratio * f - 1) < 0.05 or abs(ratio / f - 1) < 0.05 for f in _SPLIT_FACTORS):
                s.iloc[:i] = s.iloc[:i] * ratio
                actions.append(f"{c}: unadjusted split {s.index[i].date()} ratio {ratio:.4f} -> history rescaled")
            else:
                actions.append(f"{c}: UNREPAIRED jump {ret.iloc[i]:.2%} on {s.index[i].date()} (check manually)")
        p[c] = s
    return p, actions

def clean_prices(prices, ffill_limit=5, max_abs_ret=0.25):
    """Returns (full, aligned, report).
    full    : union calendar, forward-filled (<= ffill_limit days), NaN before listing
    aligned : inner-joined rows (no NaN) -> used for risk estimation
    report  : data quality diagnostics
    """
    p = prices.sort_index()
    p = p[~p.index.duplicated(keep="last")]
    p = p.dropna(axis=1, how="all")
    p = p.where(p > 0)                              # non-positive prices are errors
    p, repairs = repair_glitches(p, max_abs_ret, )
    full = p.ffill(limit=ffill_limit)
    aligned = full.dropna()
    first = {c: full[c].first_valid_index() for c in full.columns}
    rets = aligned.pct_change().dropna()
    sus = rets.where(rets.abs() > max_abs_ret).stack().dropna()
    report = {
        "repairs": repairs,
        "n_assets": full.shape[1],
        "sample_start": aligned.index[0].date().isoformat(),
        "sample_end": aligned.index[-1].date().isoformat(),
        "n_obs": len(aligned),
        "limiting_asset": max(first, key=lambda c: first[c]),
        "first_valid_date": {c: d.date().isoformat() for c, d in first.items()},
        "missing_pct_before_ffill": (prices.isna().mean() * 100).round(2).to_dict(),
        "suspect_returns(|r|>%.0f%%)" % (max_abs_ret * 100): {f"{d.date()}|{c}": round(float(v), 4) for (d, c), v in sus.items()},
    }
    assert aligned.index.is_monotonic_increasing and not aligned.isna().any().any()
    return full, aligned, report


def to_returns(aligned_prices):
    return aligned_prices.pct_change().dropna()
