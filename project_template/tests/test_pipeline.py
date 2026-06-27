"""
Task 8 - Unit & integration tests.

Run:  pytest tests/test_pipeline.py -v
"""

import os
import sys
import pandas as pd
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.config import STOCK_DATA_DIR, PROCESSED_PARQUET, SQLITE_DB_PATH


# --------------------------------------------------------------------- #
# Data collection
# --------------------------------------------------------------------- #
def test_csv_files_exist():
    """At least one ticker CSV should exist after running data collection."""
    files = [f for f in os.listdir(STOCK_DATA_DIR) if f.endswith("_stock_data.csv")]
    assert files, "Run data_collection/stock_downloader.py first"


def test_csv_has_required_columns():
    files = [f for f in os.listdir(STOCK_DATA_DIR) if f.endswith("_stock_data.csv")]
    if not files:
        pytest.skip("No CSVs yet")
    df = pd.read_csv(os.path.join(STOCK_DATA_DIR, files[0]))
    for col in ["Date", "Open", "High", "Low", "Close", "Volume"]:
        assert col in df.columns


# --------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------- #
def test_processed_parquet():
    if not os.path.exists(PROCESSED_PARQUET):
        pytest.skip("Run preprocessing first")
    df = pd.read_parquet(PROCESSED_PARQUET)
    for col in ["MA_7", "MA_30", "MA_90", "RSI", "Volatility",
                "Daily_Return", "Sharpe_Ratio"]:
        assert col in df.columns, f"missing {col}"
    assert df["RSI"].between(0, 100).mean() > 0.95, "RSI should be in [0,100]"


# --------------------------------------------------------------------- #
# Database
# --------------------------------------------------------------------- #
def test_database_load():
    if not os.path.exists(SQLITE_DB_PATH):
        pytest.skip("Run database setup first")
    from sql_interface.database_manager import DatabaseManager
    dm = DatabaseManager()
    tickers = dm.get_tickers()
    assert tickers, "No tickers in DB"
    df = dm.get_stock_data(tickers[0], days=5)
    assert len(df) > 0


# --------------------------------------------------------------------- #
# Classifier (lightweight, doesn't need Spark)
# --------------------------------------------------------------------- #
def test_classifier_feature_extraction():
    if not os.path.exists(PROCESSED_PARQUET):
        pytest.skip("Run preprocessing first")
    from ml_models.investment_classifier import extract_features, FEATURE_NAMES
    df = pd.read_parquet(PROCESSED_PARQUET)
    df.columns = [c.lower() for c in df.columns]
    ticker = df["ticker"].iloc[0]
    sub = df[df["ticker"] == ticker].tail(252)
    feats = extract_features(sub)
    assert set(FEATURE_NAMES) == set(feats.keys())


def test_compute_score_range():
    from ml_models.investment_classifier import compute_score
    dummy = {k: 0.0 for k in
             ["total_return", "return_7d", "return_30d", "avg_rsi",
              "current_rsi", "rsi_volatility", "avg_volatility",
              "current_volatility", "sharpe_ratio", "avg_sharpe",
              "ma7_vs_ma30", "ma30_vs_ma90", "price_vs_ma30",
              "price_vs_ma90", "avg_volume", "current_price", "max_drawdown"]}
    dummy["current_rsi"] = 50.0
    s = compute_score(dummy)
    assert 0 <= s <= 10


# --------------------------------------------------------------------- #
# Chatbot intent detection
# --------------------------------------------------------------------- #
def test_intent_detection():
    from chatbot.ai_prediction_chatbot import detect_intent, detect_ticker, detect_days
    assert detect_intent("Predict AAPL next 7 days") == "prediction"
    assert detect_intent("Show TSLA history") == "data"
    assert detect_intent("What is RSI?") == "chat"
    assert detect_ticker("predict AAPL next week", ["AAPL", "MSFT"]) == "AAPL"
    assert detect_days("next 14 days") == 14
    assert detect_days("hello") == 7  # default
