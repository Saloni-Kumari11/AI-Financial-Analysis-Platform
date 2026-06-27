"""
Task 3 - SQLite database manager.

Creates the schema, loads processed Parquet data, and exposes
simple query methods used by the dashboard and chatbot.
"""

import os
import logging
import sqlite3
from contextlib import contextmanager
from typing import List, Optional

import pandas as pd

from config.config import SQLITE_DB_PATH, PROCESSED_PARQUET

logger = logging.getLogger(__name__)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS stock_data (
    ticker        TEXT     NOT NULL,
    date          DATETIME NOT NULL,
    open          REAL,
    high          REAL,
    low           REAL,
    close         REAL,
    volume        INTEGER,
    ma_7          REAL,
    ma_30         REAL,
    ma_90         REAL,
    rsi           REAL,
    volatility    REAL,
    daily_return  REAL,
    sharpe_ratio  REAL,
    PRIMARY KEY (ticker, date)
);

CREATE INDEX IF NOT EXISTS idx_stock_ticker ON stock_data(ticker);
CREATE INDEX IF NOT EXISTS idx_stock_date   ON stock_data(date);
"""


class DatabaseManager:
    """Thin wrapper around sqlite3 for the processed stock data."""

    def __init__(self, db_path: str = SQLITE_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_schema()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self):
        with self._conn() as conn:
            conn.executescript(SCHEMA_SQL)

    # ------------------------------------------------------------------ #
    def load_from_parquet(self, parquet_path: str = PROCESSED_PARQUET) -> int:
        """Bulk-load the processed parquet into the stock_data table."""
        if not os.path.exists(parquet_path):
            raise FileNotFoundError(parquet_path)

        df = pd.read_parquet(parquet_path)
        df.columns = [c.lower() for c in df.columns]
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

        # Ensure all schema columns exist
        expected = [
            "ticker", "date", "open", "high", "low", "close", "volume",
            "ma_7", "ma_30", "ma_90", "rsi", "volatility",
            "daily_return", "sharpe_ratio",
        ]
        for col in expected:
            if col not in df.columns:
                df[col] = None
        df = df[expected]

        with self._conn() as conn:
            conn.execute("DELETE FROM stock_data")
            df.to_sql("stock_data", conn, if_exists="append", index=False)
            n = conn.execute("SELECT COUNT(*) FROM stock_data").fetchone()[0]
        logger.info("Loaded %d rows into stock_data", n)
        return n

    # ------------------------------------------------------------------ #
    # Query helpers
    # ------------------------------------------------------------------ #
    def get_stock_data(self, ticker: str, days: Optional[int] = None) -> pd.DataFrame:
        q = "SELECT * FROM stock_data WHERE ticker = ? ORDER BY date ASC"
        with self._conn() as conn:
            df = pd.read_sql_query(q, conn, params=(ticker.upper(),))
        if days:
            df = df.tail(days).reset_index(drop=True)
        return df

    def get_latest_prices(self) -> pd.DataFrame:
        q = """
        SELECT ticker, MAX(date) AS date,
               close, ma_7, ma_30, ma_90, rsi, volatility
        FROM stock_data
        GROUP BY ticker
        """
        with self._conn() as conn:
            df = pd.read_sql_query(q, conn)
        # The above MAX(date) trick doesn't reliably return matching close;
        # do a proper join instead
        q2 = """
        SELECT s.ticker, s.date, s.close, s.ma_7, s.ma_30, s.ma_90,
               s.rsi, s.volatility, s.sharpe_ratio
        FROM stock_data s
        JOIN (SELECT ticker, MAX(date) AS max_date
              FROM stock_data GROUP BY ticker) m
        ON s.ticker = m.ticker AND s.date = m.max_date
        ORDER BY s.ticker
        """
        with self._conn() as conn:
            return pd.read_sql_query(q2, conn)

    def get_tickers(self) -> List[str]:
        with self._conn() as conn:
            rows = conn.execute("SELECT DISTINCT ticker FROM stock_data ORDER BY ticker").fetchall()
        return [r["ticker"] for r in rows]

    def execute(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql_query(sql, conn, params=params)


def main():
    logging.basicConfig(level=logging.INFO)
    dm = DatabaseManager()
    n = dm.load_from_parquet()
    print(f"Loaded {n} rows.")
    print("Latest prices:")
    print(dm.get_latest_prices())


if __name__ == "__main__":
    main()
