"""
Task 7 - Streamlit dashboard.

Reads pre-computed forecasts from data/forecasts.parquet so it never
needs to spin up Spark at runtime (run `python precompute_forecasts.py`
once after training).

Run with:
    streamlit run dashboard/dashboard_app.py
"""

import os
import sys
import logging

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Allow running via `streamlit run dashboard/dashboard_app.py` from project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.config import TICKERS, DATA_DIR
from sql_interface.database_manager import DatabaseManager
from ml_models.investment_classifier import InvestmentClassifier, FEATURE_NAMES

logger = logging.getLogger(__name__)

st.set_page_config(page_title="AI Financial Analysis Platform",
                   page_icon="📈", layout="wide")


@st.cache_resource
def get_db():
    return DatabaseManager()


@st.cache_resource
def get_classifier():
    try:
        return InvestmentClassifier().load()
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Classifier not loaded: {exc}")
        return None


@st.cache_data
def get_forecasts():
    """Load pre-computed forecasts (run `python precompute_forecasts.py` first)."""
    path = os.path.join(DATA_DIR, "forecasts.parquet")
    if not os.path.exists(path):
        return None
    df = pd.read_parquet(path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


db = get_db()
available_tickers = db.get_tickers() or TICKERS

st.title("📈 AI-Powered Financial Analysis Platform")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Stock Data", "📉 Indicators", "🤖 Predictions",
    "🏷️ Classification", "📚 Model Explanations",
])

#  Tab 1: Stock data viewer  #
with tab1:
    st.subheader("Stock Data Viewer")
    ticker = st.selectbox("Ticker", available_tickers, key="tab1_ticker")
    days = st.slider("How many trading days?", 30, 1260, 252)
    df = db.get_stock_data(ticker, days=days)
    st.line_chart(df.set_index("date")["close"], use_container_width=True)
    st.dataframe(df, use_container_width=True, height=400)

#  Tab 2: Indicators  #
with tab2:
    st.subheader("Technical Indicators")
    ticker = st.selectbox("Ticker", available_tickers, key="tab2_ticker")
    df = db.get_stock_data(ticker, days=365)
    df["date"] = pd.to_datetime(df["date"])

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Moving averages**")
        st.line_chart(df.set_index("date")[["close", "ma_7", "ma_30", "ma_90"]])
    with col2:
        st.markdown("**RSI (14)**")
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(df["date"], df["rsi"], color="purple")
        ax.axhline(70, color="red", linestyle="--", linewidth=1, label="Overbought (70)")
        ax.axhline(30, color="green", linestyle="--", linewidth=1, label="Oversold (30)")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        st.pyplot(fig, clear_figure=True)

    st.markdown("**30-day Volatility**")
    st.area_chart(df.set_index("date")["volatility"])

# Tab 3: ML Predictions (from cached forecasts)  #
with tab3:
    st.subheader("Spark GBT Forecast")
    fc_all = get_forecasts()
    if fc_all is None:
        st.info(
            "No forecasts found. Run this once in the terminal:\n\n"
            "```\npython precompute_forecasts.py\n```\n"
            "Then refresh this page."
        )
    else:
        col_a, col_b = st.columns([2, 1])
        with col_a:
            ticker = st.selectbox("Ticker", available_tickers, key="tab3_ticker")
        with col_b:
            n = st.number_input("Days to display", 1, 30, 7)

        fc = fc_all[fc_all["Ticker"] == ticker].head(int(n)).reset_index(drop=True)
        hist = db.get_stock_data(ticker, days=30)

        st.dataframe(fc[["Date", "Predicted_Close"]], use_container_width=True)

        chart = pd.concat([
            hist[["date", "close"]].rename(columns={"close": "value"}).assign(kind="History"),
            fc.rename(columns={"Date": "date", "Predicted_Close": "value"})[["date", "value"]].assign(kind="Forecast"),
        ])
        chart["date"] = pd.to_datetime(chart["date"])
        pivot = chart.pivot(index="date", columns="kind", values="value")
        st.line_chart(pivot, use_container_width=True)

# Tab 4: Classification #
with tab4:
    st.subheader("Investment Classification")
    clf = get_classifier()
    if clf is None:
        st.info("Train the classifier: `python main.py` → option 4.")
    else:
        res = clf.classify_all()
        st.dataframe(res[["ticker", "score", "rule_label", "ml_label"]],
                     use_container_width=True)
        st.bar_chart(res.set_index("ticker")["score"])

#  Tab 5: Model explanations  #
with tab5:
    st.subheader("Model architectures")
    st.markdown("""
### 1. Spark GBT Forecaster
- **Algorithm:** Gradient Boosted Trees (`pyspark.ml.regression.GBTRegressor`)
- **Hyperparameters:** 100 trees, max depth 6, learning rate 0.1, subsample 0.8
- **Features (150 total):** 30 lags × 5 indicators (Close, Open, High, Low, Volume)
- **Target:** Close price 7 trading days in the future
- **Training split:** 80% train / 10% validation / 10% test (chronological per ticker)
- **Why GBT?** Handles non-linear interactions, robust to outliers, scales via Spark.

### 2. Investment Classifier
- **Algorithm:** `RandomForestClassifier(n_estimators=100, max_depth=10)`
- **Features (17 total):**
""")
    for f in FEATURE_NAMES:
        st.markdown(f"  - `{f}`")
    st.markdown("""
- **Composite Score (0-10):**
Score = 0.30·TotalReturn + 0.20·Trend + 0.15·RSI + 0.15·Volatility + 0.20·Sharpe
- **Labels:** High ≥ 7, Medium 4-7, Low < 4

### Disclaimer
Educational project only. Not financial advice.
""")