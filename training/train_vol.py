"""Train the final 5-day volatility LSTM on all cleaned data and save it for the API.

Usage: python training/train_vol.py data/clean model/vol_lstm [--seeds 0,1,2]

Same model and settings as the walk-forward study (research/compare.py --target vol), but
trained on every available year, with the last 10% of dates held out for early stopping.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.features import FEATURES, WINDOW, compute_features, ewma_vol, forward_vol, naive_vol  # noqa: E402
from core.model import make_lstm  # noqa: E402


def build(clean_dir):
    X, y, dates, ends, naive, ewma = [], [], [], [], [], []
    tickers = []
    for path in sorted(glob.glob(os.path.join(clean_dir, "*.csv"))):
        t = os.path.basename(path)[:-4]
        if t in ("cleaning_log", "summary"):
            continue
        tickers.append(t)
        df = pd.read_csv(path, parse_dates=["Date"]).set_index("Date")
        for _, seg in df.groupby("segment"):
            g = compute_features(seg)
            d = pd.Series(g.index, index=g.index)
            g["target"] = np.log(forward_vol(g["r1"]))
            g["end"], g["date"] = d.shift(-5), d.shift(-1)
            g["naive"], g["ewma"] = naive_vol(g["r1"]), ewma_vol(g["r1"])
            g = g.dropna(subset=FEATURES + ["target", "end"])
            vals = g[FEATURES].to_numpy(np.float32)
            for i in range(WINDOW - 1, len(g)):
                X.append(vals[i - WINDOW + 1: i + 1])
                y.append(g["target"].iloc[i])
                dates.append(g["date"].iloc[i])
                ends.append(g["end"].iloc[i])
                naive.append(g["naive"].iloc[i])
                ewma.append(g["ewma"].iloc[i])
    return (np.stack(X), np.array(y, np.float32), pd.to_datetime(np.array(dates)),
            pd.to_datetime(np.array(ends)), np.array(naive), np.array(ewma), tickers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clean_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    import tensorflow as tf
    X, y, dates, ends, naive, ewma, tickers = build(args.clean_dir)
    cut = np.quantile(dates.astype("int64"), 0.9)
    va = np.where(dates.astype("int64") >= cut)[0]
    tr = np.where(ends.astype("int64") < cut)[0]          # no target window overlaps validation
    mu = X[tr].reshape(-1, X.shape[2]).mean(0)
    sd = X[tr].reshape(-1, X.shape[2]).std(0) + 1e-8
    ym, ys = float(y[tr].mean()), float(y[tr].std())
    Xtr, Xva = (X[tr] - mu) / sd, (X[va] - mu) / sd
    ytr, yva = (y[tr] - ym) / ys, (y[va] - ym) / ys
    print(f"samples={len(y)} train={len(tr)} val={len(va)} stocks={len(tickers)}", flush=True)

    files, val_mae = [], []
    for s in [int(x) for x in args.seeds.split(",")]:
        tf.keras.utils.set_random_seed(s)
        m = make_lstm(tf)
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=tf.keras.losses.Huber(1.0))
        es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
        h = m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=12, batch_size=512, callbacks=[es], verbose=0)
        name = f"seed{s}.keras"
        m.save(os.path.join(args.out_dir, name))
        files.append(name)
        p = m.predict(Xva, batch_size=4096, verbose=0).ravel() * ys + ym
        val_mae.append(float(np.mean(np.abs(np.exp(p) - np.exp(y[va])))))
        print(f"seed {s}: {len(h.history['loss'])} epochs, validation MAE {val_mae[-1] * 100:.3f}%/day", flush=True)

    config = {
        "features": FEATURES, "window": WINDOW, "horizon_days": 5,
        "feature_mean": mu.tolist(), "feature_std": sd.tolist(),
        "target_mean": ym, "target_std": ys, "model_files": files,
        # one log-scale correction per baseline, fitted on training rows (as in the study)
        "naive_bias": float(np.mean(y[tr] - np.log(naive[tr]))),
        "ewma_bias": float(np.mean(y[tr] - np.log(ewma[tr]))),
        "trained_on": tickers, "data_through": str(ends.max().date()),
        "validation_from": str(dates[va].min().date()),
        "validation_mae_pct_per_day": [round(v * 100, 4) for v in val_mae],
    }
    with open(os.path.join(args.out_dir, "config.json"), "w") as fh:
        json.dump(config, fh, indent=2)
    print(json.dumps({k: v for k, v in config.items() if k not in ("feature_mean", "feature_std")}, indent=2))


if __name__ == "__main__":
    main()
