import os
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from api.main import app  # noqa: E402
from tests.test_features import fake_bars  # noqa: E402

client = TestClient(app)


def payload(df):
    return {"ticker": "TEST", "bars": [
        {"date": d.date().isoformat(), "high": r.High, "low": r.Low, "close": r.Close, "volume": r.Volume}
        for d, r in df.iterrows()]}


def test_health():
    r = client.get("/")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_model_info_has_backtest():
    r = client.get("/model").json()
    assert r["window"] == 60 and "lstm" in r["backtest_2014_2026"]


def test_predict_volatility():
    r = client.post("/predict/volatility", json=payload(fake_bars(150)))
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 < body["lstm_daily_vol_pct"] < 20
    assert len(body["seed_daily_vol_pct"]) == 3
    assert body["horizon_days"] == 5 and body["bars_used"] == 150


def test_too_few_bars():
    assert client.post("/predict/volatility", json=payload(fake_bars(50))).status_code == 422


def test_unsorted_bars():
    p = payload(fake_bars(120))
    p["bars"].reverse()
    assert client.post("/predict/volatility", json=p).status_code == 422


def test_high_below_low():
    p = payload(fake_bars(120))
    p["bars"][5]["high"] = p["bars"][5]["low"] / 2
    assert client.post("/predict/volatility", json=p).status_code == 422
