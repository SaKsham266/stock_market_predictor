"""Score next-week relative-return forecasts by how well they rank the stocks each day.

Usage: python research/evaluate_rank.py runs/<name>   (target: week_excess)
Rank IC = Spearman correlation, across stocks on one forecast date, between predicted and realized
next-week return relative to the stocks' average. Targets overlap 5 days, so t-stats use Newey-West (lag 5)
and a non-overlapping check uses every 5th date only.
"""
import glob
import math
import os
import sys

import numpy as np
import pandas as pd

run = sys.argv[1]
df = pd.concat([pd.read_csv(p, parse_dates=["date"]).assign(fold=int(p.split("fold")[-1][:-4]))
                for p in sorted(glob.glob(os.path.join(run, "preds_fold*.csv")))], ignore_index=True)
for m in ("lstm", "transformer"):
    cols = [c for c in df.columns if c.startswith(m + "_s")]
    if cols:
        df[m] = df[cols].mean(axis=1)
models = [m for m in ("reversal", "momentum", "ridge", "lstm", "transformer") if m in df.columns]


def nw_t(x, lag=5):
    x = np.asarray(x, float)
    n, mu = len(x), x.mean()
    xc = x - mu
    s = np.dot(xc, xc) / n + 2 * sum((1 - k / (lag + 1)) * np.dot(xc[k:], xc[:-k]) / n for k in range(1, lag + 1))
    return mu / math.sqrt(s / n)


def per_date(g, m):
    ic, spread = [], []
    for d, x in g.groupby("date"):
        if len(x) < 10:
            continue
        ic.append(x[m].rank().corr(x["y"].rank()))
        order = x.sort_values(m)
        spread.append(order["y"].iloc[-5:].mean() - order["y"].iloc[:5].mean())
    return np.array(ic), np.array(spread)


def score(g, m):
    ic, sp = per_date(g, m)
    nov = ic[::5]                                   # non-overlapping weeks
    t = nw_t(ic)
    return {"mean_rank_IC": ic.mean(), "IC_t(NW)": t, "IC_p": math.erfc(abs(t) / math.sqrt(2)),
            "IC_>0_%": (ic > 0).mean() * 100,
            "IC_nonoverlap": nov.mean(), "IC_nonoverlap_t": nov.mean() / (nov.std(ddof=1) / math.sqrt(len(nov))),
            "top5_minus_bottom5_%/week": sp.mean() * 100, "n_dates": len(ic)}


pd.set_option("display.width", 220)
overall = pd.DataFrame({m: score(df, m) for m in models}).T
dev = pd.DataFrame({m: score(df[df.fold <= 4], m) for m in models}).T
hold = pd.DataFrame({m: score(df[df.fold == 5], m) for m in models}).T
byfold = pd.DataFrame([{"fold": k, "model": m, "IC": per_date(g, m)[0].mean()}
                       for k, g in df.groupby("fold") for m in models]).pivot(index="fold", columns="model", values="IC")
seeds = {m: [round(per_date(df.assign(tmp=df[c]), "tmp")[0].mean(), 4) for c in df.columns if c.startswith(m + "_s")]
         for m in ("lstm", "transformer")}

for name, tab in (("ALL PERIODS", overall), ("2014-2023 (folds 1-4)", dev), ("2024-2026 (fold 5)", hold)):
    print(f"\n== {name}")
    print(tab.round(4).to_string())
print("\nMean rank IC by fold:")
print(byfold.round(4).to_string())
print("\nMean rank IC per seed:", seeds)
overall.to_csv(os.path.join(run, "results_overall.csv"))
byfold.to_csv(os.path.join(run, "results_by_fold.csv"))
