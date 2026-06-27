"""
Run once after training the GBT model. Generates forecasts for every
ticker and saves them to disk so the dashboard/chatbot don't need to
launch Spark workers at runtime (flaky on Windows).

Usage:
    python precompute_forecasts.py
"""

import os
import logging
import pandas as pd

from config.config import TICKERS, DATA_DIR
from ml_models.spark_gbt_forecaster import SparkGBTForecaster

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

FORECASTS_PATH = os.path.join(DATA_DIR, "forecasts.parquet")
MAX_DAYS = 30


def main():
    forecaster = SparkGBTForecaster().load()
    all_rows = []
    for ticker in TICKERS:
        logger.info("Forecasting %s for %d days...", ticker, MAX_DAYS)
        try:
            df = forecaster.predict_future(ticker, MAX_DAYS, seed=42)
            df["Ticker"] = ticker
            all_rows.append(df)
            logger.info("  ok, %d rows", len(df))
        except Exception as exc:
            logger.error("Failed for %s: %s", ticker, exc)

    if not all_rows:
        raise RuntimeError("No forecasts produced.")
    out = pd.concat(all_rows, ignore_index=True)
    out.to_parquet(FORECASTS_PATH, index=False)
    logger.info("Wrote %d total forecast rows -> %s", len(out), FORECASTS_PATH)
    print("\nDone! Saved forecasts for:", ", ".join(out["Ticker"].unique()))


if __name__ == "__main__":
    main()