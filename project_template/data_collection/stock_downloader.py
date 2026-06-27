"""
Task 1 - Data Collection
Fetches historical OHLCV data from Yahoo Finance and writes per-ticker CSVs.
"""

import os
import time
import logging
from typing import List, Optional

import pandas as pd
import yfinance as yf

from config.config import TICKERS, START_DATE, END_DATE, STOCK_DATA_DIR

logger = logging.getLogger(__name__)


class StockDownloader:
    """Download OHLCV history from Yahoo Finance and persist as CSV."""

    def __init__(
        self,
        tickers: Optional[List[str]] = None,
        start_date: str = START_DATE,
        end_date: str = END_DATE,
        out_dir: str = STOCK_DATA_DIR,
    ):
        self.tickers = tickers or TICKERS
        self.start_date = start_date
        self.end_date = end_date
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    def _download_one(self, ticker: str, retries: int = 3) -> pd.DataFrame:
        """Download a single ticker with exponential backoff retries."""
        for attempt in range(1, retries + 1):
            try:
                df = yf.download(
                    ticker,
                    start=self.start_date,
                    end=self.end_date,
                    progress=False,
                    auto_adjust=False,
                )
                if df is None or df.empty:
                    raise ValueError(f"No data returned for {ticker}")

                # yfinance >=0.2 returns a MultiIndex when given multiple symbols
                # but even single-symbol calls sometimes do; flatten just in case
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)

                df = df.reset_index()
                df["Ticker"] = ticker
                # Standardise columns
                keep = ["Ticker", "Date", "Open", "High", "Low", "Close", "Volume"]
                df = df[keep]
                df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
                return df
            except Exception as exc:  # noqa: BLE001
                logger.warning("Attempt %d failed for %s: %s", attempt, ticker, exc)
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Failed to download {ticker} after {retries} attempts")

    # ------------------------------------------------------------------ #
    def download_all(self) -> dict:
        """Download every configured ticker and persist CSVs."""
        results = {}
        for ticker in self.tickers:
            logger.info("Downloading %s ...", ticker)
            try:
                df = self._download_one(ticker)
                out_path = os.path.join(self.out_dir, f"{ticker}_stock_data.csv")
                df.to_csv(out_path, index=False)
                logger.info("  -> %s rows written to %s", len(df), out_path)
                results[ticker] = {"rows": len(df), "path": out_path}
            except Exception as exc:  # noqa: BLE001
                logger.error("Skipping %s: %s", ticker, exc)
                results[ticker] = {"error": str(exc)}
        return results


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    downloader = StockDownloader()
    summary = downloader.download_all()
    print("\nDownload summary:")
    for ticker, info in summary.items():
        print(f"  {ticker}: {info}")


if __name__ == "__main__":
    main()
