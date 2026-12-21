"""Features and baselines for the 5-day volatility model.

Shared by training/train_vol.py and the API, so a forecast is built exactly the way the
model was trained (the same as research/compare.py with --target vol; tests/test_features.py
checks that they match).
"""
import numpy as np
import pandas as pd

WINDOW = 60                      # trading days the model looks back over
HORIZON = 5                      # forecast: volatility of the next 5 trading days
FEATURES = ["r1", "r5", "ma10", "vol10", "hl", "volu"]
MIN_ROWS = WINDOW + 19           # 20-day volume median needs 19 earlier rows
EWMA_ALPHA = 0.06                # RiskMetrics lambda = 0.94
FLOOR = 1e-4


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: one contiguous run of trading days, ascending, with High, Low, Close, Volume."""
    g = df.copy()
    lc = np.log(g["Close"])
    g["r1"] = lc.diff()                                              # daily log return
    g["r5"] = lc.diff(5)                                             # 5-day log return
    g["ma10"] = g["Close"] / g["Close"].rolling(10).mean() - 1       # distance from 10-day average
    g["vol10"] = g["r1"].rolling(10).std()                           # 10-day volatility
    g["hl"] = np.log(g["High"] / g["Low"])                           # day's high-low range
    g["volu"] = np.log(g["Volume"] / g["Volume"].rolling(20).median())  # volume vs usual
    return g


def naive_vol(r1: pd.Series) -> pd.Series:
    """Realized volatility of the last 5 days (forecast: next week = last week)."""
    return np.sqrt((r1 ** 2).rolling(HORIZON).mean()).clip(lower=FLOOR)


def ewma_vol(r1: pd.Series) -> pd.Series:
    """RiskMetrics EWMA volatility."""
    return np.sqrt((r1 ** 2).ewm(alpha=EWMA_ALPHA, adjust=False).mean()).clip(lower=FLOOR)


def forward_vol(r1: pd.Series) -> pd.Series:
    """Target: realized volatility of the next 5 days, aligned to the forecast day."""
    return np.sqrt((r1 ** 2).rolling(HORIZON).mean().shift(-HORIZON)).clip(lower=FLOOR)


def last_window(df: pd.DataFrame) -> np.ndarray:
    """The model input for the most recent day: shape (WINDOW, len(FEATURES))."""
    f = compute_features(df).dropna(subset=FEATURES)
    if len(f) < WINDOW:
        raise ValueError(f"need at least {MIN_ROWS} trading days, got {len(df)}")
    return f[FEATURES].to_numpy(np.float32)[-WINDOW:]
