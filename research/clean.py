"""Clean 20 NSE stocks downloaded from Yahoo Finance.

Usage: python research/clean.py data/raw data/clean [--last-day YYYY-MM-DD]

The fixes below are specific to the 20 stocks and the Yahoo Finance download of 21 Dec 2026
(see the README for how each was found and checked).

Every correction is logged to <out_dir>/cleaning_log.csv.
"""
import argparse
import datetime as dt
import glob
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("raw_dir")
ap.add_argument("out_dir")
ap.add_argument("--last-day", default=None,
                help="last complete trading day to keep (default: yesterday)")
args = ap.parse_args()
RAW, OUT = args.raw_dir, args.out_dir
os.makedirs(OUT, exist_ok=True)

PRICE_COLS = ["Open", "High", "Low", "Close", "Adj Close"]
COVID = ("2020-01-01", "2021-12-31")
LAST_FULL_DAY = args.last_day or str(dt.date.today() - dt.timedelta(days=1))  # drop a partly-traded today

log = []


def note(t, date, action, detail):
    log.append({"ticker": t, "date": date, "action": action, "detail": detail})


def load(path):
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"].str[:10])
    return df.set_index("Date").sort_index()


def scale_before(df, date, factor):
    """Multiply all prices strictly before `date` by `factor` (back-adjustment)."""
    m = df.index < pd.Timestamp(date)
    df.loc[m, PRICE_COLS] = df.loc[m, PRICE_COLS] * factor


data = {os.path.basename(p)[:-4]: load(p) for p in sorted(glob.glob(os.path.join(RAW, "*.csv")))}

# ---- 1. Known data errors -------------------------------------------------
# L&T: 2006-09-27 row is at half price (1:1 bonus applied a day early).
lt = data["LT"]
lt.loc["2006-09-27", PRICE_COLS] = lt.loc["2006-09-27", PRICE_COLS] * 2
note("LT", "2006-09-27", "fixed row", "prices were halved a day before the 1:1 bonus; multiplied by 2")

# Nestle India: NSE trading starts 2010-01-08; earlier rows are flat placeholders with zero volume.
n = data["NESTLEIND"]
dropped = (n.index < "2010-01-08").sum()
data["NESTLEIND"] = n[n.index >= "2010-01-08"]
note("NESTLEIND", "2006-01-02..2010-01-07", "dropped rows", f"{dropped} placeholder rows before NSE trading began on 2010-01-08")

# Reliance: Yahoo's prices before the Jan 2006 demerger (ex-date 2006-01-18) are inconsistent
# (+19.6% jump on the ex-date when the real ex-demerger price fell). Start after it.
r = data["RELIANCE"]
dropped = (r.index < "2006-01-18").sum()
data["RELIANCE"] = r[r.index >= "2006-01-18"]
note("RELIANCE", "2006-01-02..2006-01-17", "dropped rows", f"{dropped} rows before the 2006 demerger ex-date (inconsistent adjustment)")

# ---- 2. Demergers Yahoo did not (fully) adjust ----------------------------
# Reliance / Jio Financial, ex-date 2023-07-20: discovered price 2,580 vs prior close 2,841.85.
r = data["RELIANCE"]
prev = r.loc[:"2023-07-19", "Close"].iloc[-1]
yahoo_factor = prev / (2841.85 / 2)            # Yahoo's implied factor (2024 1:1 bonus halves prices)
true_factor = 2580 / 2841.85
scale_before(r, "2023-07-20", true_factor / yahoo_factor)
note("RELIANCE", "2023-07-20", "demerger re-adjusted",
     f"Jio Financial: Yahoo factor {yahoo_factor:.4f}, exchange factor {true_factor:.4f}; earlier prices x{true_factor / yahoo_factor:.4f}")

# ITC / ITC Hotels, ex-date 2025-01-06: discovered price 455.6 vs unadjusted close 481.6.
i = data["ITC"]
prev = i.loc[:"2025-01-03", "Close"].iloc[-1]
yahoo_factor = prev / 481.6
true_factor = 455.6 / 481.6
scale_before(i, "2025-01-06", true_factor / yahoo_factor)
note("ITC", "2025-01-06", "demerger re-adjusted",
     f"ITC Hotels: Yahoo factor {yahoo_factor:.4f}, exchange factor {true_factor:.4f}; earlier prices x{true_factor / yahoo_factor:.4f}")

# Wipro / Wipro Enterprises, ex-date 2013-04-09: not adjusted at all (-12.3% that day).
# No exchange-discovered price exists, so set that day's return to the median of the other stocks.
w = data["WIPRO"]
day = pd.Timestamp("2013-04-09")
others = [d["Close"].pct_change().get(day, np.nan) for t, d in data.items() if t != "WIPRO"]
market = float(np.nanmedian(others))
prev = w.loc[:"2013-04-08", "Close"].iloc[-1]
raw_ret = w.loc[day, "Close"] / prev - 1
factor = (1 + raw_ret) / (1 + market)
scale_before(w, day, factor)
note("WIPRO", "2013-04-09", "demerger adjusted (approx.)",
     f"raw ex-date move {raw_ret * 100:+.1f}%, set to other stocks' median {market * 100:+.1f}%; earlier prices x{factor:.4f}")

# ---- 3. Rows to drop everywhere -------------------------------------------
for t, df in data.items():
    hol = df["Volume"] == 0
    if hol.any():
        note(t, ", ".join(str(d.date()) for d in df.index[hol]), "dropped rows", f"{hol.sum()} zero-volume rows (exchange holidays)")
    df = df[~hol]
    partial = df.index > LAST_FULL_DAY
    if partial.any():
        note(t, ", ".join(str(d.date()) for d in df.index[partial]), "dropped rows", "incomplete trading day")
    df = df[~partial]
    covid = (df.index >= COVID[0]) & (df.index <= COVID[1])
    note(t, f"{COVID[0]}..{COVID[1]}", "dropped rows", f"{covid.sum()} COVID-period rows")
    df = df[~covid]
    # segment id: windows must never cross the COVID gap
    df = df.copy()
    df["segment"] = (df.index > COVID[1]).astype(int)
    data[t] = df

# ---- 4. Final checks + write ----------------------------------------------
summary = []
for t, df in sorted(data.items()):
    ret = df.groupby("segment")["Close"].pct_change()
    big = ret[ret.abs() > 0.15]
    summary.append({"ticker": t, "start": df.index.min().date(), "end": df.index.max().date(),
                    "rows": len(df), "max_abs_daily_move_%": round(ret.abs().max() * 100, 1),
                    "moves_over_15%": len(big)})
    df.to_csv(os.path.join(OUT, f"{t}.csv"))

pd.DataFrame(log).to_csv(os.path.join(OUT, "cleaning_log.csv"), index=False)
s = pd.DataFrame(summary)
s.to_csv(os.path.join(OUT, "summary.csv"), index=False)
print(s.to_string(index=False))
print("\nTotal rows:", s["rows"].sum())
for e in log:
    if e["action"] != "dropped rows" or "COVID" not in e["detail"]:
        print(f"{e['ticker']:11s} {e['action']:28s} {e['detail']}")
