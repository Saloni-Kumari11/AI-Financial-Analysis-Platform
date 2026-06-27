"""
Task 1 (optional) - SEC 10-K filings downloader.

Stub implementation. Uses the SEC EDGAR REST endpoints. Honour the SEC's
fair-use policy: send a descriptive User-Agent and stay under 10 req/sec.
"""

import os
import logging
import requests
from typing import List, Optional

logger = logging.getLogger(__name__)

SEC_HEADERS = {
    "User-Agent": "Student Research Project student@example.com",
    "Accept-Encoding": "gzip, deflate",
}

CIK_LOOKUP = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "GOOGL": "0001652044",
    "AMZN": "0001018724",
    "TSLA": "0001318605",
}


class SECDownloader:
    """Fetch the latest 10-K filings index for a set of tickers."""

    def __init__(self, tickers: Optional[List[str]] = None, out_dir: str = "data/sec"):
        self.tickers = tickers or list(CIK_LOOKUP.keys())
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)

    def fetch_filings(self, ticker: str) -> dict:
        cik = CIK_LOOKUP.get(ticker)
        if not cik:
            raise ValueError(f"Unknown CIK for {ticker}")
        url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        r = requests.get(url, headers=SEC_HEADERS, timeout=30)
        r.raise_for_status()
        return r.json()

    def download_all(self):
        out = {}
        for ticker in self.tickers:
            try:
                out[ticker] = self.fetch_filings(ticker)
                logger.info("Fetched filings index for %s", ticker)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed for %s: %s", ticker, exc)
        return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    SECDownloader().download_all()
