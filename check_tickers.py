"""Check which candidate tickers have data and how far back it goes.
Usage: python check_tickers.py LTGILTBEES.NS LICNETFGSC.NS GILT5YBEES.NS LIQUIDBEES.NS
Pick a bond proxy with history back to 2015 or earlier if you want 2018-2020 in your backtest."""
import sys
import yfinance as yf

cands = sys.argv[1:] or ["LTGILTBEES.NS", "LICNETFGSC.NS", "GILT5YBEES.NS", "LIQUIDBEES.NS",
                         "GOLDBEES.NS", "NIFTYBEES.NS"]
for t in cands:
    try:
        d = yf.download(t, start="2005-01-01", auto_adjust=True, progress=False)["Close"].dropna()
        if len(d) == 0:
            print(f"{t:16s} NO DATA")
        else:
            r = d.pct_change().abs().max()
            r = float(r.iloc[0]) if hasattr(r, "iloc") else float(r)
            print(f"{t:16s} first={d.index[0].date()} last={d.index[-1].date()} rows={len(d)} max|ret|={r:.1%}")
    except Exception as e:
        print(f"{t:16s} ERROR {e}")
