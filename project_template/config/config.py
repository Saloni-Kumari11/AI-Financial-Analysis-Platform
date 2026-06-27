"""
Central configuration for the AI-Powered Financial Analysis Platform.

Change paths, tickers, model hyperparameters, and LLM endpoints here.
"""

import os
from datetime import date

# ------------------------------------------------------------------ #
# Paths
# ------------------------------------------------------------------ #
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
STOCK_DATA_DIR = os.path.join(DATA_DIR, "stock_data")
PROCESSED_PARQUET = os.path.join(DATA_DIR, "processed_stocks.parquet")
SQLITE_DB_PATH = os.path.join(DATA_DIR, "financial_data.db")
MODELS_DIR = os.path.join(PROJECT_ROOT, "trained_models")
GBT_MODEL_DIR = os.path.join(MODELS_DIR, "spark_gbt")
CLASSIFIER_MODEL_PATH = os.path.join(MODELS_DIR, "investment_classifier.joblib")

for _d in (DATA_DIR, STOCK_DATA_DIR, MODELS_DIR):
    os.makedirs(_d, exist_ok=True)

# ------------------------------------------------------------------ #
# Data collection
# ------------------------------------------------------------------ #
TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
START_DATE = "2020-01-01"
END_DATE = date.today().isoformat()

# ------------------------------------------------------------------ #
# Feature engineering
# ------------------------------------------------------------------ #
MA_WINDOWS = [7, 30, 90]
RSI_PERIOD = 14
VOLATILITY_WINDOW = 30
LAG_DAYS = 30
LAG_INDICATORS = ["Close", "Open", "High", "Low", "Volume"]
FORECAST_HORIZON = 7

# ------------------------------------------------------------------ #
# Spark
# ------------------------------------------------------------------ #
SPARK_APP_NAME = "FinancialAnalysisPlatform"
SPARK_MASTER = "local[*]"
SPARK_CONFIG = {
    "spark.sql.shuffle.partitions": "8",
    "spark.driver.memory": "4g",
    "spark.sql.execution.arrow.pyspark.enabled": "true",
    # --- Windows networking fix: force Spark to bind to localhost --- #
    "spark.driver.host": "127.0.0.1",
    "spark.driver.bindAddress": "127.0.0.1",
    "spark.python.worker.reuse": "true",
    "spark.python.worker.connectionTimeout": "600000",
}

# ------------------------------------------------------------------ #
# GBT Hyperparameters
# ------------------------------------------------------------------ #
GBT_PARAMS = {
    "maxIter": 100,
    "maxDepth": 6,
    "stepSize": 0.1,
    "subsamplingRate": 0.8,
    "seed": 42,
}

# ------------------------------------------------------------------ #
# Classifier
# ------------------------------------------------------------------ #
CLASSIFIER_PARAMS = {
    "n_estimators": 100,
    "max_depth": 10,
    "random_state": 42,
}

SCORE_HIGH = 7.0
SCORE_MEDIUM = 4.0

# ------------------------------------------------------------------ #
# LLM / Ollama
# ------------------------------------------------------------------ #
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# ------------------------------------------------------------------ #
# Streamlit
# ------------------------------------------------------------------ #
DASHBOARD_PORT = 8501