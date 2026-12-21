"""Walk-forward comparison of forecasters on 20 NSE stocks (next-day return, 5-day volatility,
next-week return, next-week return relative to the other stocks).

Models: ridge regression, LSTM, patch transformer, against each task's baselines.
Usage:
    python research/compare.py data/clean runs/<name> --target {return,vol,week,week_excess}
        [--folds 1,2,3,4,5] [--seeds 0,1,2] [--models ridge,lstm,transformer]
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd

WINDOW = 60
TARGET = "return"
FEATURES = ["r1", "r5", "ma10", "vol10", "hl", "volu"]
FOLDS = {  # test periods (inclusive); training uses everything before the test start
    1: ("2014-01-01", "2015-12-31"),
    2: ("2016-01-01", "2017-12-31"),
    3: ("2018-01-01", "2019-12-31"),
    4: ("2022-01-01", "2023-12-31"),
    5: ("2024-01-01", "2026-12-31"),
}


# ----------------------------------------------------------------------------- data
WEEK_FEATURES = ["mkt_r1", "mkt_r5", "ex_r5", "ex_r20", "ex_r60"]   # added for the weekly targets


def load_all(clean_dir):
    data = {}
    for path in sorted(glob.glob(os.path.join(clean_dir, "*.csv"))):
        t = os.path.basename(path)[:-4]
        if t not in ("cleaning_log", "summary"):
            data[t] = pd.read_csv(path, parse_dates=["Date"]).set_index("Date")
    return data


def features(df, mkt):
    out = []
    for _, g in df.groupby("segment"):
        g = g.copy()
        lc = np.log(g["Close"])
        g["r1"] = lc.diff()
        g["r5"] = lc.diff(5)
        g["ma10"] = g["Close"] / g["Close"].rolling(10).mean() - 1
        g["vol10"] = g["r1"].rolling(10).std()
        g["hl"] = np.log(g["High"] / g["Low"])
        g["volu"] = np.log(g["Volume"] / g["Volume"].rolling(20).median())
        d = pd.Series(g.index, index=g.index)
        if TARGET in ("week", "week_excess"):
            m = mkt.reindex(g.index)
            g["mkt_r1"] = m
            g["mkt_r5"] = m.rolling(5).sum()
            g["ex_r5"] = g["r5"] - g["mkt_r5"]
            g["ex_r20"] = lc.diff(20) - m.rolling(20).sum()
            g["ex_r60"] = lc.diff(60) - m.rolling(60).sum()
        if TARGET == "return":
            g["target"] = g["r1"].shift(-1)                      # next-day log return
            g["end_date"] = d.shift(-1)
        elif TARGET in ("week", "week_excess"):
            g["target"] = g["r1"].rolling(5).sum().shift(-5)     # next 5 trading days' log return
            g["end_date"] = d.shift(-5)
        else:
            r2 = g["r1"] ** 2
            fwd = np.sqrt(r2.rolling(5).mean().shift(-5)).clip(lower=1e-4)   # next 5 days' realized vol
            g["target"] = np.log(fwd)
            g["end_date"] = d.shift(-5)
            g["naive_vol"] = np.sqrt(r2.rolling(5).mean()).clip(lower=1e-4)  # last 5 days' realized vol
            g["ewma_vol"] = np.sqrt(r2.ewm(alpha=0.06, adjust=False).mean()).clip(lower=1e-4)  # RiskMetrics
        g["target_date"] = d.shift(-1)
        out.append(g.dropna(subset=FEATURES + ["target", "end_date"]))
    return pd.concat(out)


def build_samples(clean_dir):
    data = load_all(clean_dir)
    # market = equal-weight average daily log return of the 20 stocks
    r1 = pd.concat({t: np.log(d["Close"]).groupby(d["segment"]).diff() for t, d in data.items()}, axis=1)
    mkt = r1.mean(axis=1)
    feats = {t: features(d, mkt) for t, d in data.items()}
    if TARGET == "week_excess":
        # next-week return minus the average next-week return of all stocks with a target that day
        allt = pd.concat({t: f["target"] for t, f in feats.items()}, axis=1)
        cs_mean = allt.mean(axis=1)
        for t, f in feats.items():
            f["target"] = f["target"] - cs_mean.reindex(f.index)

    X, y, dates, tick = [], [], [], []
    extra = {"origin": [], "end": [], "naive_vol": [], "ewma_vol": [], "reversal": [], "momentum": []}
    for t, f in feats.items():
        for _, g in f.groupby("segment"):
            vals = g[FEATURES].to_numpy(np.float32)
            for i in range(WINDOW - 1, len(g)):
                X.append(vals[i - WINDOW + 1: i + 1])
                y.append(g["target"].iloc[i])
                dates.append(g["target_date"].iloc[i])
                tick.append(t)
                extra["origin"].append(g.index[i])
                extra["end"].append(g["end_date"].iloc[i])
                if TARGET == "vol":
                    extra["naive_vol"].append(g["naive_vol"].iloc[i])
                    extra["ewma_vol"].append(g["ewma_vol"].iloc[i])
                if TARGET == "week_excess":
                    extra["reversal"].append(-g["ex_r5"].iloc[i])     # last week's relative losers bounce
                    extra["momentum"].append(g["ex_r60"].iloc[i])     # 3-month relative winners keep winning
    extra = {k: (pd.to_datetime(np.array(v)) if k in ("origin", "end") else np.array(v, np.float64))
             for k, v in extra.items()}
    return (np.stack(X), np.array(y, np.float32), pd.to_datetime(np.array(dates)),
            np.array(tick), extra)


def garch_vol(clean_dir, ticker, train_end, origins):
    """GARCH(1,1) fitted on returns up to train_end; 5-day-average vol forecast at each origin."""
    from arch import arch_model
    df = pd.read_csv(os.path.join(clean_dir, f"{ticker}.csv"), parse_dates=["Date"]).set_index("Date")
    r = (np.log(df["Close"]).groupby(df["segment"]).diff() * 100).dropna()
    last = r.index[r.index <= train_end][-1]
    res = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1).fit(last_obs=last, disp="off")
    f = res.forecast(horizon=5, start=r.index[0], reindex=True).variance.mean(axis=1)
    return np.sqrt(f.reindex(origins).to_numpy()) / 100


# ----------------------------------------------------------------------------- models
def make_lstm(tf):
    m = tf.keras.Sequential([
        tf.keras.layers.Input((WINDOW, len(FEATURES))),
        tf.keras.layers.LSTM(64, return_sequences=True),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dense(1),
    ])
    return m


def make_transformer(tf, patch=5, d=32, heads=2, layers=2):
    L = tf.keras.layers
    inp = L.Input((WINDOW, len(FEATURES)))
    n = WINDOW // patch
    x = L.Reshape((n, patch * len(FEATURES)))(inp)          # 12 patches of 5 days
    x = L.Dense(d)(x)
    pos = tf.keras.layers.Embedding(n, d)(tf.range(n))
    x = x + pos
    for _ in range(layers):
        a = L.MultiHeadAttention(num_heads=heads, key_dim=d // heads, dropout=0.1)(x, x)
        x = L.LayerNormalization()(x + a)
        f = L.Dense(2 * d, activation="gelu")(x)
        f = L.Dropout(0.1)(L.Dense(d)(f))
        x = L.LayerNormalization()(x + f)
    x = L.GlobalAveragePooling1D()(x)
    return tf.keras.Model(inp, L.Dense(1)(x))


def fit_nn(kind, Xtr, ytr, Xva, yva, Xte, seed):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    m = make_lstm(tf) if kind == "lstm" else make_transformer(tf)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=tf.keras.losses.Huber(1.0))
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    h = m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=12, batch_size=512,
              callbacks=[es], verbose=0)
    return m.predict(Xte, batch_size=4096, verbose=0).ravel(), len(h.history["loss"])


def fit_ridge(Xtr, ytr, Xva, yva, Xte):
    from sklearn.linear_model import Ridge
    a, b, c = (x.reshape(len(x), -1) for x in (Xtr, Xva, Xte))
    best = min((np.mean((Ridge(alpha=al).fit(a, ytr).predict(b) - yva) ** 2), al)
               for al in (1, 10, 100, 1e3, 1e4, 1e5, 1e6))
    return Ridge(alpha=best[1]).fit(np.vstack([a, b]), np.concatenate([ytr, yva])).predict(c), best[1]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clean_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--folds", default="1,2,3,4,5")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--models", default="ridge,lstm,transformer")
    ap.add_argument("--target", default="return", choices=["return", "vol", "week", "week_excess"])
    args = ap.parse_args()
    global TARGET, FEATURES
    TARGET = args.target
    if TARGET in ("week", "week_excess"):
        FEATURES = FEATURES + WEEK_FEATURES
    os.makedirs(args.out_dir, exist_ok=True)

    X, y, dates, tick, extra = build_samples(args.clean_dir)
    ends = extra["end"]
    print(f"samples={len(y)}  window={WINDOW}  features={len(FEATURES)}", flush=True)

    for k in [int(f) for f in args.folds.split(",")]:
        start, end = map(pd.Timestamp, FOLDS[k])
        tr_all = np.where(ends < start)[0]          # target window must end before the test period
        te = np.where((dates >= start) & (dates <= end))[0]
        # last 10% of training dates = validation for early stopping / ridge alpha
        cut = np.quantile(dates[tr_all].astype("int64"), 0.9)
        va = tr_all[dates[tr_all].astype("int64") >= cut]
        tr = tr_all[ends[tr_all].astype("int64") < cut]      # purge overlap with validation

        mu = X[tr].reshape(-1, X.shape[2]).mean(0)
        sd = X[tr].reshape(-1, X.shape[2]).std(0) + 1e-8
        ys = y[tr].std()
        ym = 0.0 if TARGET != "vol" else float(y[tr].mean())   # center log-vol
        norm = lambda idx: (X[idx] - mu) / sd
        Xtr, Xva, Xte = norm(tr), norm(va), norm(te)
        ytr, yva = (y[tr] - ym) / ys, (y[va] - ym) / ys

        info = {"fold": k, "train": int(len(tr)), "val": int(len(va)), "test": int(len(te))}
        rows = pd.DataFrame({"date": dates[te], "ticker": tick[te], "y": y[te]})
        if TARGET in ("return", "week", "week_excess"):
            rows["naive"] = 0.0
            if TARGET == "week_excess":
                rows["reversal"] = extra["reversal"][te]
                rows["momentum"] = extra["momentum"][te]
        else:
            # baselines in log-vol, each rescaled by one factor fitted on the training rows
            g_all = np.full(len(y), np.nan)
            for t in np.unique(tick):
                m = tick == t
                train_end = ends[tr_all][tick[tr_all] == t].max()   # last day any training target uses
                g_all[m] = garch_vol(args.clean_dir, t, train_end, extra["origin"][m])
            for name, base in (("naive", extra["naive_vol"]), ("ewma", extra["ewma_vol"]), ("garch", g_all)):
                lb = np.log(base)
                bias = np.nanmean(y[tr_all] - lb[tr_all])
                rows[name] = lb[te] + bias
                info[f"{name}_bias"] = round(float(bias), 4)
        for model in args.models.split(","):
            t0 = time.time()
            if model == "ridge":
                p, alpha = fit_ridge(Xtr, ytr, Xva, yva, Xte)
                rows["ridge"] = p * ys + ym
                info["ridge_alpha"] = alpha
            else:
                for s in [int(x) for x in args.seeds.split(",")]:
                    p, ep = fit_nn(model, Xtr, ytr, Xva, yva, Xte, s)
                    rows[f"{model}_s{s}"] = p * ys + ym
                    info[f"{model}_s{s}_epochs"] = ep
            info[f"{model}_sec"] = round(time.time() - t0, 1)
            print(f"fold {k} {model}: {info[f'{model}_sec']}s", flush=True)
        rows.to_csv(os.path.join(args.out_dir, f"preds_fold{k}.csv"), index=False)
        with open(os.path.join(args.out_dir, f"info_fold{k}.json"), "w") as fh:
            json.dump(info, fh)
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
