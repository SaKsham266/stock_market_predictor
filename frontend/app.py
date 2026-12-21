"""Streamlit front end for the volatility forecaster and the research results.

Run (with the API running): streamlit run frontend/app.py
"""
import datetime as dt
import os

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
TICKERS = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "HINDUNILVR", "ITC",
           "LT", "BHARTIARTL", "KOTAKBANK", "AXISBANK", "ASIANPAINT", "MARUTI", "SUNPHARMA",
           "TITAN", "ULTRACEMCO", "NESTLEIND", "BAJFINANCE", "WIPRO"]
HISTORY_DAYS = 250

st.set_page_config(page_title="NIFTY 50 Volatility Forecaster", page_icon="📉", layout="wide")
st.title("NIFTY 50 Volatility Forecaster")
st.caption("Forecasts how much a stock is likely to swing over the next 5 trading days. "
           "It predicts the size of moves, not their direction. Research project, not investment advice.")

with st.sidebar:
    api_url = st.text_input("API URL", os.getenv("API_URL", "http://127.0.0.1:8000"))
    source = st.radio("Data source", ["Yahoo Finance", "Upload CSV"])
    ticker = st.selectbox("Stock (NSE)", TICKERS) if source == "Yahoo Finance" else None
    upload = st.file_uploader("CSV with Date, High, Low, Close, Volume", type="csv") \
        if source == "Upload CSV" else None


@st.cache_data(ttl=3600, show_spinner="Downloading prices...")
def fetch(symbol):
    import yfinance as yf
    df = yf.Ticker(f"{symbol}.NS").history(period="2y", auto_adjust=False)
    df.index = pd.to_datetime(df.index.date)
    today = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).date()
    return df[df.index.date < today][["High", "Low", "Close", "Volume"]]   # completed days only


def read_upload(file):
    df = pd.read_csv(file)
    df.columns = [c.strip().capitalize() for c in df.columns]
    df["Date"] = pd.to_datetime(df["Date"])
    return df.set_index("Date").sort_index()[["High", "Low", "Close", "Volume"]]


forecast_tab, research_tab = st.tabs(["Forecast", "Research results"])

# ------------------------------------------------------------------------------------- forecast
with forecast_tab:
    data, name = None, None
    try:
        if source == "Yahoo Finance":
            data, name = fetch(ticker), ticker
        elif upload is not None:
            data, name = read_upload(upload), os.path.splitext(upload.name)[0]
    except Exception as e:  # noqa: BLE001
        st.error(f"Couldn't load prices: {e}")

    if data is None or data.empty:
        st.info("Pick a stock, or upload a CSV, to see a forecast.")
    else:
        data = data[data["Volume"] > 0].tail(HISTORY_DAYS)
        r1 = np.log(data["Close"]).diff()
        realized = (np.sqrt((r1 ** 2).rolling(5).mean()) * 100).rename("vol")

        c1, c2, c3 = st.columns(3)
        c1.metric("Last close", f"₹{data['Close'].iloc[-1]:,.2f}", f"{r1.iloc[-1] * 100:+.2f}%")
        c2.metric("Last 5 days' volatility", f"{realized.iloc[-1]:.2f}% / day")
        c3.metric("Data through", data.index[-1].strftime("%d %b %Y"))

        key = f"fc_{name}_{data.index[-1].date()}"
        if st.button("Forecast next 5 days' volatility", type="primary"):
            bars = [{"date": d.date().isoformat(), "high": float(r.High), "low": float(r.Low),
                     "close": float(r.Close), "volume": float(r.Volume)} for d, r in data.iterrows()]
            try:
                resp = requests.post(f"{api_url}/predict/volatility",
                                     json={"ticker": name, "bars": bars}, timeout=30)
                if resp.ok:
                    st.session_state[key] = resp.json()
                else:
                    st.error(f"API error {resp.status_code}: {resp.json().get('detail', resp.text)}")
            except requests.RequestException as e:
                st.error(f"Couldn't reach the API at {api_url}: {e}")

        fc = st.session_state.get(key)
        if fc:
            lstm = fc["lstm_daily_vol_pct"]
            a, b, c = st.columns(3)
            a.metric("LSTM forecast", f"{lstm:.2f}% / day")
            a.caption(f"≈ {fc['lstm_annualized_vol_pct']:.1f}% a year")
            b.metric("EWMA baseline", f"{fc['ewma_daily_vol_pct']:.2f}% / day")
            c.metric("Last week's level (naive)", f"{fc['naive_daily_vol_pct']:.2f}% / day")
            st.write(
                f"Over the next 5 trading days, a typical daily move for **{name}** is expected to be "
                f"about **±{lstm:.2f}%**, or roughly ±{lstm * np.sqrt(5):.1f}% over the whole week. "
                "On most days the stock should move less than this, and on a few days more.")

        colors = alt.Scale(domain=["Realized (last 5 days)", "LSTM forecast", "EWMA", "Naive"],
                           range=["#9aa0a6", "#1b7f3b", "#1f6fd1", "#e07b00"])
        hist = realized.dropna().tail(120).reset_index()
        hist.columns = ["Date", "vol"]
        hist["series"] = "Realized (last 5 days)"
        layers = [alt.Chart(hist).mark_line().encode(
            x=alt.X("Date:T", title=None), y=alt.Y("vol:Q", title="Daily volatility (%)"),
            color=alt.Color("series:N", title=None, scale=colors))]
        if fc:
            nxt = pd.bdate_range(data.index[-1], periods=6)       # the coming 5 trading days
            pts = pd.DataFrame({"Date": [nxt[0]] * 3, "End": [nxt[-1]] * 3,
                                "vol": [fc["naive_daily_vol_pct"], fc["ewma_daily_vol_pct"], fc["lstm_daily_vol_pct"]],
                                "series": ["Naive", "EWMA", "LSTM forecast"]})          # LSTM drawn on top
            layers.append(alt.Chart(pts).mark_rule(strokeWidth=5).encode(
                x="Date:T", x2="End:T", y="vol:Q", color=alt.Color("series:N", title=None, scale=colors),
                tooltip=["series", alt.Tooltip("vol:Q", format=".2f", title="% / day")]))
        st.subheader("Volatility: last 120 days and the 5-day forecast")
        st.altair_chart(alt.layer(*layers).properties(height=280).configure_legend(orient="bottom"),
                        use_container_width=True)

        st.subheader("Price")
        price = data["Close"].reset_index()
        price.columns = ["Date", "Close"]
        st.altair_chart(alt.Chart(price).mark_line().encode(
            x=alt.X("Date:T", title=None), y=alt.Y("Close:Q", title="Close (₹)", scale=alt.Scale(zero=False))
        ).properties(height=240), use_container_width=True)

# ------------------------------------------------------------------------------------- research
with research_tab:
    st.markdown(
        "20 NIFTY 50 stocks, daily data 2006–2026 (COVID 2020–21 removed), about 89,000 samples. "
        "Every model was tested walk-forward on five periods (2014–15, 2016–17, 2018–19, 2022–23, 2024–26), "
        "trained only on earlier data, with 3 seeds per neural model. "
        "Significance uses the Diebold–Mariano test.")

    NAMES = {"naive": "Naive", "ewma": "EWMA", "garch": "GARCH(1,1)", "ridge": "Ridge regression",
             "lstm": "LSTM", "transformer": "Transformer", "reversal": "Reversal rule", "momentum": "Momentum rule"}

    def table(path):
        return pd.read_csv(os.path.join(RESULTS, path), index_col=0)

    def pval(p):
        return "—" if pd.isna(p) else ("< 0.001" if p < 0.001 else f"{p:.3f}")

    def show(df, cols, naive_name=None):
        out = df[list(cols)].rename(columns=cols).rename(index=NAMES)
        if naive_name:
            out = out.rename(index={"Naive": naive_name})
        for c in out.columns:
            out[c] = out[c].map(pval) if c.startswith("p-value") else out[c].round(3)
        st.dataframe(out, use_container_width=True)

    st.subheader("1. Next 5 days' volatility: the LSTM beats GARCH")
    v = table("volatility/results_overall.csv")
    st.markdown(f"The LSTM's error is **{v.loc['lstm', 'MAE_skill_vs_garch_%']:.1f}% lower than GARCH(1,1)** "
                f"(p < 0.001), and it won in all 5 test periods and on 19 of 20 stocks. "
                f"On QLIKE, a loss that penalizes forecasting too low, GARCH stays slightly ahead.")
    skill = v["MAE_skill_vs_garch_%"].rename(index=NAMES).reset_index()
    skill.columns = ["Model", "Error reduction vs GARCH (%)"]
    st.altair_chart(alt.Chart(skill).mark_bar().encode(
        x=alt.X("Error reduction vs GARCH (%):Q"), y=alt.Y("Model:N", sort="-x", title=None),
        color=alt.condition(alt.datum["Error reduction vs GARCH (%)"] > 0, alt.value("#2b7a4b"), alt.value("#b3261e"))
    ).properties(height=220), use_container_width=True)
    show(v, {"MAE_%": "Avg error (%/day)", "RMSE_%": "RMSE (%/day)", "QLIKE": "QLIKE",
             "MAE_skill_vs_garch_%": "Error reduction vs GARCH (%)", "DM_p_vs_garch": "p-value vs GARCH"},
         naive_name="Naive (last week)")
    ret_cols = {"MAE_%": "Avg error (%)", "MAE_skill_vs_naive_%": "Error reduction vs zero (%)",
                "direction_acc_%": "Up/down accuracy (%)", "DM_p": "p-value vs zero"}

    st.subheader("2. Next-day return: no model beats predicting zero")
    show(table("next_day_return/results_overall.csv"), ret_cols, naive_name="Zero (accuracy = always up)")

    st.subheader("3. Next-week return: no model beats predicting zero")
    show(table("next_week_return/results_overall.csv"), ret_cols, naive_name="Zero (accuracy = always up)")

    st.subheader("4. Ranking stocks by next week's return vs the others")
    rk = table("next_week_relative_return/results_overall.csv")
    st.markdown("Rank IC = how well a model's ordering of the 20 stocks matches the actual order (0 = random). "
                "The LSTM beats random, but a one-line **reversal rule** (last week's relative losers bounce) "
                "beats every model, and is the only method that held up in 2024–26.")
    show(rk, {"mean_rank_IC": "Rank IC", "IC_p": "p-value vs random", "IC_>0_%": "Days with IC > 0 (%)",
              "top5_minus_bottom5_%/week": "Top 5 minus bottom 5 (%/week, before costs)"})
    st.markdown("**Rank IC by test period** (1 = 2014–15 … 5 = 2024–26)")
    byp = table("next_week_relative_return/results_by_fold.csv").rename(columns=NAMES)
    st.dataframe(byp[[c for c in NAMES.values() if c in byp.columns]].round(4), use_container_width=True)

st.caption("Data: Yahoo Finance, checked and cleaned (see README). For learning and research only; not investment advice.")
