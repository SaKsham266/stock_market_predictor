# Stock Volatility & Return Forecasting (NIFTY 50)

An LSTM forecasts the next 5 trading days' volatility of NIFTY 50 stocks **6.5% more accurately than GARCH(1,1)**, the standard econometric model. It did better in all 5 walk-forward test periods (2014–2026) and on 19 of 20 stocks (Diebold–Mariano p < 0.001). The same models could **not** predict next-day or next-week returns better than predicting zero. The repo has the full study, a FastAPI service for the volatility model, and a Streamlit front end.

![tests](https://github.com/SaKsham266/stock_market_predictor/actions/workflows/tests.yml/badge.svg)

## Results

Data: 20 NIFTY 50 stocks, daily, 2006–2026, with COVID (2020–2021) removed, about 89,000 samples. Each model was trained only on data before each test period, with 3 random seeds per neural model (averaged). Full tables are in [`results/`](results).

### 1. Volatility over the next 5 trading days

| Model | Avg error (% / day) | vs GARCH | p-value vs GARCH | QLIKE |
|---|---|---|---|---|
| Naive (last week's volatility) | 0.667 | −28.1% | < 0.001 | 1.338 |
| EWMA (RiskMetrics, λ = 0.94) | 0.520 | +0.1% | 0.88 | 0.637 |
| GARCH(1,1) | 0.521 | — | — | **0.507** |
| Ridge regression | 0.493 | +5.3% | < 0.001 | 0.511 |
| **LSTM** | **0.487** | **+6.5%** | **< 0.001** | 0.520 |
| Transformer (patch) | 0.495 | +5.0% | < 0.001 | 0.525 |

The LSTM beat GARCH in every test period (by 4.5% to 14.3%), in all 3 seeds and on 19 of 20 stocks. On QLIKE, a loss that penalizes forecasting too low, GARCH stays slightly ahead. The learned models forecast a typical (median) volatility, which runs a little low for that loss.

### 2. Next-day return

| Model | Avg error | vs zero | Up/down accuracy | p-value |
|---|---|---|---|---|
| Zero ("always up" for accuracy) | 1.127% | — | 50.8% | — |
| Ridge regression | 1.128% | −0.08% | 50.7% | 0.61 |
| LSTM | 1.128% | −0.13% | 50.8% | 0.70 |
| Transformer | 1.129% | −0.21% | 50.7% | 0.26 |

### 3. Next-week return

| Model | Avg error | vs zero | Up/down accuracy | p-value |
|---|---|---|---|---|
| Zero ("always up" for accuracy) | 2.604% | — | 53.6% | — |
| Ridge regression | 2.601% | +0.12% | 53.5% | 0.45 |
| LSTM | 2.604% | 0.00% | 53.0% | 0.87 |
| Transformer | 2.603% | +0.03% | 52.5% | 0.76 |

For both return targets, the models learned to predict values close to zero. There was no usable signal in past prices and volume.

### 4. Ranking the stocks by next week's return relative to the others

Rank IC is the daily correlation between a model's ordering of the 20 stocks and their actual order (0 = random).

| Method | 2014–2023 | 2024–2026 | All | p-value |
|---|---|---|---|---|
| **Reversal rule** (last week's relative losers bounce) | 0.043 | 0.031 | **0.040** | < 0.001 |
| LSTM | 0.042 | −0.007 | 0.028 | 0.001 |
| Ridge regression | 0.034 | 0.000 | 0.024 | 0.004 |
| Transformer | 0.025 | −0.007 | 0.016 | 0.06 |
| Momentum rule (3-month relative winners) | −0.016 | −0.037 | −0.022 | 0.04 |

The LSTM ranks better than random but does not beat the one-line reversal rule, which is the only method that held up in 2024–26.

## Models and baselines

All learned models see the last 60 trading days of six features: daily return, 5-day return, distance from the 10-day average, 10-day volatility, daily high–low range, and volume relative to its 20-day median. The weekly return tasks add five market features: the average return of the 20 stocks over 1 and 5 days, and the stock's return relative to that average over 5, 20 and 60 days.

- **Ridge regression**: linear model on the flattened window; penalty chosen on validation data.
- **LSTM**: 2 layers (64 and 32 units) with dropout 0.2.
- **Transformer**: the 60 days are split into 12 five-day patches (as in PatchTST), followed by 2 attention layers with 2 heads.
- **Baselines**: zero for returns; naive, EWMA and GARCH(1,1) for volatility (each given one scale correction fitted on training data); reversal and momentum rules for ranking.

Neural models use Huber loss, Adam, batch 512 and early stopping on the last 10% of training dates.

## How it was tested

- **Walk-forward**: five test periods (2014–15, 2016–17, 2018–19, 2022–23, 2024–26). Each model was trained only on earlier data, and any training target that overlapped the test or validation period was removed.
- **Significance**: Diebold–Mariano tests on daily average losses, with Newey–West errors for the overlapping 5-day targets.
- **Checks**: targets were recomputed independently from the cleaned prices, and `tests/test_features.py` checks that the API builds features exactly as the study did.

## Data cleaning

Yahoo Finance prices were checked stock by stock (`research/check_data.py`). All 39 splits and bonuses were verified, and the following were fixed (`research/clean.py`, log in [`results/data_cleaning`](results/data_cleaning)):

| Stock | Problem | Fix |
|---|---|---|
| Wipro | 2013 Wipro Enterprises demerger not adjusted (fake −12.3% day) | That day's move set to the other stocks' median; earlier prices rescaled |
| Reliance | 2023 Jio Financial demerger only partly adjusted | Rescaled with the exchange-discovered price (₹2,580 vs ₹2,841.85) |
| ITC | 2025 ITC Hotels demerger only partly adjusted | Rescaled with the exchange-discovered price (₹455.6 vs ₹481.6) |
| Reliance | Prices before the January 2006 demerger inconsistent (fake +19.6% day) | Series starts 18 Jan 2006 |
| L&T | 27 Sep 2006 at half price (bonus applied a day early) | Row corrected |
| Nestlé India | Flat placeholder prices before NSE trading began on 8 Jan 2010 | Series starts 8 Jan 2010 |

Exchange-holiday placeholder rows, any partly traded current day and the COVID period were also removed.

## Run the app

```bash
pip install -r requirements.txt
uvicorn api.main:app --reload            # API at http://127.0.0.1:8000 (docs at /docs)
streamlit run frontend/app.py            # front end at http://localhost:8501
```

Or with Docker: `docker compose up --build`.

The front end downloads the chosen stock's last two years from Yahoo Finance (or reads an uploaded CSV with Date, High, Low, Close, Volume). It sends them to the API and shows the LSTM forecast next to EWMA and last week's volatility, plus a tab with the research results.

### API

`POST /predict/volatility` takes at least 79 daily bars (oldest first) and returns the forecast in % per day:

```json
{"ticker": "RELIANCE", "bars": [{"date": "2026-08-03", "high": 1412.0, "low": 1390.5, "close": 1401.2, "volume": 8123456}, "..."]}
```

`GET /` reports health, and `GET /model` returns the model settings and its backtest results.

## Reproduce the study

```bash
python research/download_data.py data/raw
python research/check_data.py data/raw
python research/clean.py data/raw data/clean
python research/compare.py data/clean runs/vol --target vol            # also: return, week, week_excess
python research/evaluate_vol.py runs/vol                                # evaluate.py / evaluate_rank.py for the others
python training/train_vol.py data/clean model/vol_lstm                  # final model served by the API
```

The full study takes about 2 hours on a laptop CPU. Newer downloads will extend the data, so numbers can differ slightly from the tables above (data used: through 18 Dec 2026).

## Project structure

```
research/   download, check, clean, walk-forward comparison, evaluation
results/    result tables for all four experiments and the cleaning log
core/       features and model shared by training and the API
training/   trains the final volatility LSTM
model/      saved LSTM ensemble (3 seeds) and its config
api/        FastAPI service
frontend/   Streamlit app
tests/      feature-consistency and API tests (run in GitHub Actions)
```

## Limitations

- 20 large-cap stocks only. Results may not carry over to smaller or less traded stocks.
- Removing 2020–21 makes the test periods calmer than real trading would be.
- The 2024–26 period was looked at during the study, so it is not a fully untouched holdout.
- The volatility forecasts are median-type. They are best on absolute error and slightly behind GARCH on QLIKE.

This is a learning and research project, not investment advice.
