"""Score 5-day volatility forecasts.

Usage: python research/evaluate_vol.py runs/<name>   (target: vol)
All forecasts are log daily volatility; metrics are on volatility in % per day.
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
models = [m for m in ("naive", "ewma", "garch", "ridge", "lstm", "transformer") if m in df.columns]
real = np.exp(df["y"])


def dm(g, m, bench):
    """Diebold-Mariano on absolute error, daily cross-stock mean, Newey-West lag 5 (targets overlap 5 days)."""
    r = np.exp(g["y"])
    d = ((np.exp(g[bench]) - r).abs() - (np.exp(g[m]) - r).abs()).groupby(g["date"]).mean().to_numpy()
    n, mu = len(d), d.mean()
    dc = d - mu
    s = np.dot(dc, dc) / n + 2 * sum((1 - k / 6) * np.dot(dc[k:], dc[:-k]) / n for k in range(1, 6))
    t = mu / math.sqrt(s / n)
    return t, math.erfc(abs(t) / math.sqrt(2))


def score(g, m):
    r = np.exp(g["y"])
    f = np.exp(g[m])
    e = f - r
    qlike = (r ** 2 / f ** 2 - np.log(r ** 2 / f ** 2) - 1).mean()
    out = {"MAE_%": e.abs().mean() * 100, "RMSE_%": math.sqrt((e ** 2).mean()) * 100, "QLIKE": qlike}
    for b in ("naive", "garch"):
        mae_b = (np.exp(g[b]) - r).abs().mean()
        out[f"MAE_skill_vs_{b}_%"] = (1 - e.abs().mean() / mae_b) * 100
    if m != "garch":
        out["DM_t_vs_garch"], out["DM_p_vs_garch"] = dm(g, m, "garch")
    return out


overall = pd.DataFrame({m: score(df, m) for m in models}).T
byfold = pd.DataFrame([{"fold": k, "test_start": g["date"].min().date(), "test_end": g["date"].max().date(),
                        "model": m, **score(g, m)} for k, g in df.groupby("fold") for m in models])
spread = {}
for m in ("lstm", "transformer"):
    cols = [c for c in df.columns if c.startswith(m + "_s")]
    if cols:
        spread[m] = tuple(round(score(df.assign(tmp=df[c]), "tmp")["MAE_skill_vs_garch_%"], 2) for c in cols)

overall.to_csv(os.path.join(run, "results_overall.csv"))
byfold.to_csv(os.path.join(run, "results_by_fold.csv"), index=False)
pd.set_option("display.width", 220)
print(f"Test rows: {len(df)}  stocks: {df['ticker'].nunique()}  days: {df['date'].nunique()}  "
      f"mean realized 5-day vol: {real.mean() * 100:.2f}%/day")
print(overall.round(3).to_string())
print("\nMAE skill vs GARCH by fold (%):")
print(byfold.pivot(index=["fold", "test_start", "test_end"], columns="model", values="MAE_skill_vs_garch_%").round(2).to_string())
print("\nSkill vs GARCH per seed:", spread)
