"""
Task 2 - PySpark feature engineering.

Loads raw CSVs into Spark, computes technical indicators
(MA_7/30/90, RSI-14, 30-day volatility, daily return, Sharpe ratio),
fills missing values, and writes a single Parquet output.
"""

import os
import sys
import logging
from typing import Optional

# ---- Point PySpark to the venv's python.exe ------------------------- #
# Without these env vars, Spark on Windows often fails with
# "Python worker failed to connect back".
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

# ---- Java 17+ compatibility shim for PySpark 3.5 -------------------- #
_JAVA_OPTS = (
    "--add-opens=java.base/java.lang=ALL-UNNAMED "
    "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED "
    "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED "
    "--add-opens=java.base/java.io=ALL-UNNAMED "
    "--add-opens=java.base/java.nio=ALL-UNNAMED "
    "--add-opens=java.base/java.util=ALL-UNNAMED "
    "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED"
)
existing = os.environ.get("JAVA_TOOL_OPTIONS", "")
if "--add-opens=java.base/java.lang=ALL-UNNAMED" not in existing:
    os.environ["JAVA_TOOL_OPTIONS"] = (existing + " " + _JAVA_OPTS).strip()

from pyspark.sql import SparkSession, DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, DateType, DoubleType, LongType
)

from config.config import (
    STOCK_DATA_DIR, PROCESSED_PARQUET, MA_WINDOWS, RSI_PERIOD,
    VOLATILITY_WINDOW, SPARK_APP_NAME, SPARK_MASTER, SPARK_CONFIG,
)

logger = logging.getLogger(__name__)


def get_spark(app_name: str = SPARK_APP_NAME) -> SparkSession:
    """Build (or fetch) the shared SparkSession."""
    builder = SparkSession.builder.appName(app_name).master(SPARK_MASTER)
    for k, v in SPARK_CONFIG.items():
        builder = builder.config(k, v)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


class SparkPreprocessor:
    """Compute technical indicators on the raw stock CSVs."""

    SCHEMA = StructType([
        StructField("Ticker", StringType(), False),
        StructField("Date", DateType(), False),
        StructField("Open", DoubleType(), True),
        StructField("High", DoubleType(), True),
        StructField("Low", DoubleType(), True),
        StructField("Close", DoubleType(), True),
        StructField("Volume", LongType(), True),
    ])

    def __init__(self, spark: Optional[SparkSession] = None,
                 csv_dir: str = STOCK_DATA_DIR,
                 output_path: str = PROCESSED_PARQUET):
        self.spark = spark or get_spark()
        self.csv_dir = csv_dir
        self.output_path = output_path

    # ------------------------------------------------------------------ #
    def load_raw(self) -> DataFrame:
        """Read all per-ticker CSVs as one Spark DataFrame."""
        path = os.path.join(self.csv_dir, "*_stock_data.csv")
        df = (self.spark.read
              .option("header", True)
              .option("inferSchema", True)
              .csv(path))

        for col in ["Open", "High", "Low", "Close"]:
            if col in df.columns:
                df = df.withColumn(col, F.col(col).cast(DoubleType()))
        df = df.withColumn("Volume", F.col("Volume").cast(LongType()))
        df = df.withColumn("Date", F.to_date(F.col("Date")))
        df = df.dropna(subset=["Close", "Ticker", "Date"])
        return df

    # ------------------------------------------------------------------ #
    @staticmethod
    def _w(ticker_partition: str = "Ticker"):
        return Window.partitionBy(ticker_partition).orderBy("Date")

    def add_moving_averages(self, df: DataFrame) -> DataFrame:
        for n in MA_WINDOWS:
            w = self._w().rowsBetween(-(n - 1), 0)
            df = df.withColumn(f"MA_{n}", F.avg("Close").over(w))
        return df

    def add_daily_return(self, df: DataFrame) -> DataFrame:
        w = self._w()
        prev_close = F.lag("Close", 1).over(w)
        df = df.withColumn(
            "Daily_Return",
            F.when(prev_close.isNotNull() & (prev_close != 0),
                   (F.col("Close") - prev_close) / prev_close).otherwise(F.lit(0.0))
        )
        return df

    def add_rsi(self, df: DataFrame, period: int = RSI_PERIOD) -> DataFrame:
        """Standard 14-day RSI using simple moving average of gains/losses."""
        w = self._w()
        prev_close = F.lag("Close", 1).over(w)
        change = F.col("Close") - prev_close

        df = df.withColumn("_gain", F.when(change > 0, change).otherwise(0.0))
        df = df.withColumn("_loss", F.when(change < 0, -change).otherwise(0.0))

        roll = self._w().rowsBetween(-(period - 1), 0)
        df = df.withColumn("_avg_gain", F.avg("_gain").over(roll))
        df = df.withColumn("_avg_loss", F.avg("_loss").over(roll))

        df = df.withColumn(
            "RSI",
            F.when(F.col("_avg_loss") == 0, F.lit(100.0))
             .otherwise(100.0 - (100.0 / (1.0 + F.col("_avg_gain") / F.col("_avg_loss"))))
        )
        return df.drop("_gain", "_loss", "_avg_gain", "_avg_loss")

    def add_volatility(self, df: DataFrame, window: int = VOLATILITY_WINDOW) -> DataFrame:
        w = self._w().rowsBetween(-(window - 1), 0)
        df = df.withColumn("Volatility", F.stddev_samp("Daily_Return").over(w))
        return df

    def add_sharpe(self, df: DataFrame, window: int = VOLATILITY_WINDOW) -> DataFrame:
        w = self._w().rowsBetween(-(window - 1), 0)
        mean_r = F.avg("Daily_Return").over(w)
        std_r = F.stddev_samp("Daily_Return").over(w)
        df = df.withColumn(
            "Sharpe_Ratio",
            F.when((std_r.isNull()) | (std_r == 0), F.lit(0.0)).otherwise(mean_r / std_r)
        )
        return df

    # ------------------------------------------------------------------ #
    def engineer_features(self, df: DataFrame) -> DataFrame:
        df = self.add_daily_return(df)
        df = self.add_moving_averages(df)
        df = self.add_rsi(df)
        df = self.add_volatility(df)
        df = self.add_sharpe(df)
        numeric_cols = [c for c, t in df.dtypes if t in ("double", "float")]
        df = df.fillna(0.0, subset=numeric_cols)
        return df

    # ------------------------------------------------------------------ #
    def run(self) -> str:
        logger.info("Loading raw CSVs from %s", self.csv_dir)
        df = self.load_raw()
        logger.info("Raw rows: %d", df.count())
        df = self.engineer_features(df)
        df = df.orderBy("Ticker", "Date")
        (df.coalesce(1)
            .write.mode("overwrite").parquet(self.output_path))
        logger.info("Wrote processed parquet -> %s", self.output_path)
        return self.output_path


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    pp = SparkPreprocessor()
    pp.run()


if __name__ == "__main__":
    main()