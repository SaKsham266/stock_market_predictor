"""Score walk-forward predictions against the naive baseline.

Usage: python research/evaluate.py runs/<name>   (targets: return, week)
Writes <run_dir>/results_overall.csv and results_by_fold.csv.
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

# ensemble the seeds of each neural model, keep single seeds for spread
for m in ("lstm", "transformer"):
    cols = [c for c in df.columns if c.startswith(m + "_s")]
    if cols:
        df[m] = df[cols].mean(axis=1)
models = [m for m in ("naive", "ridge", "lstm", "transformer") if m in df.columns]


def dm_test(g, model):
    """Diebold-Mariano on squared error: daily cross-stock mean of (naive loss - model loss)."""
    diff = ((g["y"] - g["naive"]) ** 2 - (g["y"] - g[model]) ** 2).groupby(g["date"]).mean()
    d = diff.to_numpy()
    n = len(d)
    mean = d.mean()
    dc = d - mean
    lag = 5
    s = np.dot(dc, dc) / n + 2 * sum((1 - k / (lag + 1)) * np.dot(dc[k:], dc[:-k]) / n for k in range(1, lag + 1))
    t = mean / math.sqrt(s / n)
    p = math.erfc(abs(t) / math.sqrt(2))
    return t, p


def score(g, m):
    e = g["y"] - g[m]
    nz = g["y"] != 0
    out = {
        "MAE_%": e.abs().mean() * 100,
        "RMSE_%": math.sqrt((e ** 2).mean()) * 100,
        "MAE_skill_vs_naive_%": (1 - e.abs().mean() / (g["y"] - g["naive"]).abs().mean()) * 100,
        "MSE_skill_vs_naive_%": (1 - (e ** 2).mean() / ((g["y"] - g["naive"]) ** 2).mean()) * 100,
    }
    if m != "naive":
        out["direction_acc_%"] = (np.sign(g.loc[nz, m]) == np.sign(g.loc[nz, "y"])).mean() * 100
        t, p = dm_test(g, m)
        out["DM_t"], out["DM_p"] = t, p
    else:
        out["direction_acc_%"] = (g.loc[nz, "y"] > 0).mean() * 100   # 'always up' baseline
    return out


overall = pd.DataFrame({m: score(df, m) for m in models}).T
byfold = []
for k, g in df.groupby("fold"):
    for m in models:
        byfold.append({"fold": k, "test_start": g["date"].min().date(), "test_end": g["date"].max().date(),
                       "model": m, **score(g, m)})
byfold = pd.DataFrame(byfold)

# seed spread
spread = {}
for m in ("lstm", "transformer"):
    cols = [c for c in df.columns if c.startswith(m + "_s")]
    if cols:
        sk = [score(df.assign(tmp=df[c]), "tmp")["MAE_skill_vs_naive_%"] for c in cols]
        spread[m] = (min(sk), max(sk))

overall.to_csv(os.path.join(run, "results_overall.csv"))
byfold.to_csv(os.path.join(run, "results_by_fold.csv"), index=False)
pd.set_option("display.width", 200)
print(f"Test rows: {len(df)}  stocks: {df['ticker'].nunique()}  days: {df['date'].nunique()}")
print(f"Share of up days in test: {(df.loc[df.y != 0, 'y'] > 0).mean() * 100:.1f}%\n")
print(overall.round(3).to_string())
print("\nMAE skill vs naive by fold (%):")
print(byfold.pivot(index=["fold", "test_start", "test_end"], columns="model",
                   values="MAE_skill_vs_naive_%").round(2).to_string())
print("\nDirection accuracy by fold (%):")
print(byfold.pivot(index="fold", columns="model", values="direction_acc_%").round(1).to_string())
print("\nSeed spread of MAE skill (min, max):", {k: tuple(round(x, 2) for x in v) for k, v in spread.items()})
