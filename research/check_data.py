"""Print date range, splits/bonuses, gaps and >15% one-day moves for each raw CSV.

Usage: python research/check_data.py data/raw
"""
import sys, glob, os
import pandas as pd, numpy as np
d = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(d, "*.csv"))):
    t = os.path.basename(f)[:-4]
    df = pd.read_csv(f)
    df["Date"] = pd.to_datetime(df["Date"].str[:10])
    df = df.set_index("Date").sort_index()
    dup = df.index.duplicated().sum()
    nan = df[["Open","High","Low","Close","Adj Close"]].isna().any(axis=1).sum()
    zero = (df["Close"] <= 0).sum()
    zvol = (df["Volume"] == 0).sum()
    bad_hl = (df["High"] < df["Low"]).sum()
    gaps = df.index.to_series().diff().dt.days
    big_gaps = gaps[gaps > 7]
    r = df["Close"].pct_change()
    jumps = r[r.abs() > 0.15]
    splits = df.loc[df["Stock Splits"] > 0, "Stock Splits"]
    print(f"== {t}: {df.index.min().date()} -> {df.index.max().date()}  rows={len(df)}  dup={dup} nan={nan} zero={zero} zerovol={zvol} high<low={bad_hl}")
    if len(splits): print("   splits/bonus:", ", ".join(f"{i.date()} x{v:g}" for i, v in splits.items()))
    if len(big_gaps): print("   gaps>7d:", ", ".join(f"{i.date()}({int(v)}d)" for i, v in big_gaps.items()))
    if len(jumps): print("   |1-day move|>15%:", ", ".join(f"{i.date()} {v*100:+.1f}%" for i, v in jumps.items()))
