"""Download 20 years of daily NSE data for the 20 stocks used in this project.

Usage: python research/download_data.py data/raw

Keeps Yahoo's split-adjusted Close, the dividend-adjusted 'Adj Close', and the split and
dividend records, so research/check_data.py can verify every corporate action.
"""
import os
import sys

import yfinance as yf

TICKERS = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "HINDUNILVR", "ITC",
           "LT", "BHARTIARTL", "KOTAKBANK", "AXISBANK", "ASIANPAINT", "MARUTI", "SUNPHARMA",
           "TITAN", "ULTRACEMCO", "NESTLEIND", "BAJFINANCE", "WIPRO"]

out = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
os.makedirs(out, exist_ok=True)
for t in TICKERS:
    df = yf.Ticker(f"{t}.NS").history(start="2006-01-01", auto_adjust=False, actions=True)
    df.to_csv(os.path.join(out, f"{t}.csv"))
    print(t, df.index.min().date(), "->", df.index.max().date(), len(df), "rows")
