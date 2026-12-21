from datetime import date
from typing import List, Optional

from pydantic import BaseModel, Field


class Bar(BaseModel):
    date: date
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    volume: float = Field(ge=0)


class VolatilityRequest(BaseModel):
    ticker: Optional[str] = None
    bars: List[Bar] = Field(description="Daily bars, oldest first; at least 80 trading days")


class VolatilityResponse(BaseModel):
    ticker: Optional[str]
    last_date: date
    horizon_days: int
    lstm_daily_vol_pct: float = Field(description="LSTM forecast of daily volatility over the next 5 trading days")
    lstm_annualized_vol_pct: float
    seed_daily_vol_pct: List[float]
    ewma_daily_vol_pct: float = Field(description="EWMA baseline, same scale correction as in the study")
    naive_daily_vol_pct: float = Field(description="Last week's volatility baseline, same scale correction")
    last_5d_realized_vol_pct: float
    bars_used: int
