"""FastAPI service for the 5-day volatility LSTM.

Run: uvicorn api.main:app --reload
"""
import math
import os
import sys

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from api.schemas import VolatilityRequest, VolatilityResponse  # noqa: E402
from core.features import HORIZON, MIN_ROWS, ewma_vol, last_window, naive_vol  # noqa: E402
from core.model import VolatilityEnsemble  # noqa: E402

MODEL_DIR = os.getenv("MODEL_DIR", os.path.join(ROOT, "model", "vol_lstm"))
RESULTS = os.path.join(ROOT, "results", "volatility", "results_overall.csv")

app = FastAPI(title="NIFTY 50 Volatility Forecaster",
              description="Forecasts the next 5 trading days' daily volatility with an LSTM ensemble.")
model = VolatilityEnsemble(MODEL_DIR)


@app.get("/")
def health():
    return {"status": "ok", "model": "5-day volatility LSTM", "seeds": len(model.models),
            "data_through": model.config["data_through"]}


@app.get("/model")
def model_info():
    """Model settings and the walk-forward backtest it comes from."""
    cfg = {k: v for k, v in model.config.items() if k not in ("feature_mean", "feature_std")}
    if os.path.exists(RESULTS):
        r = pd.read_csv(RESULTS, index_col=0)
        cfg["backtest_2014_2026"] = {
            m: {"MAE_pct_per_day": round(r.loc[m, "MAE_%"], 3),
                "MAE_skill_vs_garch_pct": round(r.loc[m, "MAE_skill_vs_garch_%"], 2)}
            for m in r.index}
    return cfg


@app.post("/predict/volatility", response_model=VolatilityResponse)
def predict_volatility(req: VolatilityRequest):
    df = pd.DataFrame([b.model_dump() for b in req.bars])
    if df.empty:
        raise HTTPException(422, "No bars sent.")
    df["date"] = pd.to_datetime(df["date"])
    if df["date"].duplicated().any():
        raise HTTPException(422, "Dates must be unique.")
    if not df["date"].is_monotonic_increasing:
        raise HTTPException(422, "Bars must be sorted oldest first.")
    if (df["high"] < df["low"]).any():
        raise HTTPException(422, "Every bar needs high >= low.")
    df = df[df["volume"] > 0]                    # exchange-holiday placeholder rows
    if len(df) < MIN_ROWS:
        raise HTTPException(422, f"Need at least {MIN_ROWS} trading days with volume, got {len(df)}.")

    df = df.rename(columns=str.capitalize).set_index("Date")
    window = last_window(df)
    lstm, seeds = model.predict(window)

    r1 = np.log(df["Close"]).diff()
    raw_naive = float(naive_vol(r1).iloc[-1])
    naive = raw_naive * math.exp(model.config["naive_bias"])
    ewma = float(ewma_vol(r1).iloc[-1]) * math.exp(model.config["ewma_bias"])

    return VolatilityResponse(
        ticker=req.ticker, last_date=df.index[-1].date(), horizon_days=HORIZON,
        lstm_daily_vol_pct=round(lstm * 100, 4),
        lstm_annualized_vol_pct=round(lstm * math.sqrt(252) * 100, 2),
        seed_daily_vol_pct=[round(s * 100, 4) for s in seeds],
        ewma_daily_vol_pct=round(ewma * 100, 4),
        naive_daily_vol_pct=round(naive * 100, 4),
        last_5d_realized_vol_pct=round(raw_naive * 100, 4),
        bars_used=len(df),
    )
