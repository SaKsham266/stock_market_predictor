import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research"))

from core.features import FEATURES, MIN_ROWS, WINDOW, compute_features, forward_vol, last_window  # noqa: E402


def fake_bars(n=200, seed=0):
    rng = np.random.default_rng(seed)
    close = 1000 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    high = close * (1 + rng.uniform(0, 0.02, n))
    low = close * (1 - rng.uniform(0, 0.02, n))
    vol = rng.integers(1_000_000, 5_000_000, n).astype(float)
    idx = pd.bdate_range("2025-01-01", periods=n)
    return pd.DataFrame({"High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)


def test_features_match_research_code():
    """The served features must be exactly the ones the study trained on."""
    import compare
    compare.TARGET = "vol"
    df = fake_bars()
    research = compare.features(df.assign(segment=0), None)
    full = compute_features(df)
    full["target"] = np.log(forward_vol(full["r1"]))
    ours = full.loc[research.index]
    np.testing.assert_allclose(ours[FEATURES].to_numpy(), research[FEATURES].to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(ours["target"].to_numpy(), research["target"].to_numpy(), rtol=1e-12)


def test_last_window_shape_and_min_rows():
    w = last_window(fake_bars(MIN_ROWS))
    assert w.shape == (WINDOW, len(FEATURES))
    assert np.isfinite(w).all()


def test_too_few_rows_raises():
    try:
        last_window(fake_bars(MIN_ROWS - 1))
    except ValueError:
        return
    raise AssertionError("expected ValueError")
