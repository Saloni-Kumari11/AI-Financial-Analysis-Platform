"""
Task 4 - Spark MLlib Gradient Boosted Trees time-series forecaster.

Builds 150 lagged features (5 indicators x 30 lags), trains a GBTRegressor
to predict Close 7 days into the future, evaluates on a held-out test set,
and provides `predict_future(ticker, num_days)` for chatbot / dashboard use.
"""

import os
import logging
import math
import random
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from pyspark.sql import SparkSession, DataFrame, Window
from pyspark.sql import functions as F
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import GBTRegressor, GBTRegressionModel
from pyspark.ml.evaluation import RegressionEvaluator

from config.config import (
    PROCESSED_PARQUET, GBT_MODEL_DIR, GBT_PARAMS,
    LAG_DAYS, LAG_INDICATORS, FORECAST_HORIZON,
)
from preprocessing.spark_preprocessor import get_spark

logger = logging.getLogger(__name__)


class SparkGBTForecaster:
    """End-to-end GBT pipeline for next-N-day price forecasting."""

    def __init__(
        self,
        spark: Optional[SparkSession] = None,
        parquet_path: str = PROCESSED_PARQUET,
        model_dir: str = GBT_MODEL_DIR,
        lag_days: int = LAG_DAYS,
        horizon: int = FORECAST_HORIZON,
        indicators: Optional[List[str]] = None,
    ):
        self.spark = spark or get_spark()
        self.parquet_path = parquet_path
        self.model_dir = model_dir
        self.lag_days = lag_days
        self.horizon = horizon
        self.indicators = indicators or LAG_INDICATORS
        self.feature_cols = [
            f"{ind}_lag_{i}" for ind in self.indicators for i in range(1, lag_days + 1)
        ]
        self.model: Optional[PipelineModel] = None

    # ------------------------------------------------------------------ #
    # Feature engineering
    # ------------------------------------------------------------------ #
    def _add_lag_batch(self, df: DataFrame, start: int, end: int) -> DataFrame:
        """Add lag columns [start, end] for every indicator (batched to avoid SO errors)."""
        w = Window.partitionBy("Ticker").orderBy("Date")
        for ind in self.indicators:
            for i in range(start, end + 1):
                df = df.withColumn(f"{ind}_lag_{i}", F.lag(F.col(ind), i).over(w))
        df = df.cache()
        df.count()  # materialise this batch
        return df

    def build_features(self, df: DataFrame) -> DataFrame:
        """Create lagged features in 3 batches of 10 to avoid StackOverflowError."""
        logger.info("Building lag features (1-10)...")
        df = self._add_lag_batch(df, 1, 10)
        logger.info("Building lag features (11-20)...")
        df = self._add_lag_batch(df, 11, 20)
        logger.info("Building lag features (21-30)...")
        df = self._add_lag_batch(df, 21, 30)

        # Target = Close shifted -horizon (i.e. value `horizon` days into the future)
        w = Window.partitionBy("Ticker").orderBy("Date")
        df = df.withColumn("target", F.lead(F.col("Close"), self.horizon).over(w))

        # Drop rows where any feature or target is null
        df = df.dropna(subset=self.feature_cols + ["target"])
        return df

    # ------------------------------------------------------------------ #
    # Train / evaluate
    # ------------------------------------------------------------------ #
    def train(self) -> dict:
        df = self.spark.read.parquet(self.parquet_path)
        df = self.build_features(df)

        # Time-respecting split: order by date and slice 80/10/10
        df = df.orderBy("Ticker", "Date")
        total = df.count()
        train_n = int(total * 0.8)
        val_n = int(total * 0.1)

        # Use row numbers so the split is reproducible and chronological per ticker
        w_all = Window.partitionBy("Ticker").orderBy("Date")
        df = df.withColumn("row_idx", F.row_number().over(w_all))
        # We split per ticker by relative position
        df = df.withColumn(
            "ticker_rows",
            F.count("*").over(Window.partitionBy("Ticker"))
        ).withColumn(
            "pct", F.col("row_idx") / F.col("ticker_rows")
        )

        train_df = df.filter(F.col("pct") <= 0.8)
        val_df   = df.filter((F.col("pct") > 0.8) & (F.col("pct") <= 0.9))
        test_df  = df.filter(F.col("pct") > 0.9)

        logger.info("Split sizes  train=%d  val=%d  test=%d",
                    train_df.count(), val_df.count(), test_df.count())

        assembler = VectorAssembler(inputCols=self.feature_cols, outputCol="features")
        gbt = GBTRegressor(
            featuresCol="features",
            labelCol="target",
            **GBT_PARAMS,
        )
        pipeline = Pipeline(stages=[assembler, gbt])

        logger.info("Training GBT...")
        self.model = pipeline.fit(train_df)

        metrics = {
            "train": self._evaluate(train_df, "train"),
            "val":   self._evaluate(val_df, "val"),
            "test":  self._evaluate(test_df, "test"),
        }

        os.makedirs(self.model_dir, exist_ok=True)
        self.model.write().overwrite().save(self.model_dir)
        logger.info("Model saved to %s", self.model_dir)
        return metrics

    def _evaluate(self, df: DataFrame, name: str) -> dict:
        preds = self.model.transform(df).select("target", "prediction")
        rmse = RegressionEvaluator(labelCol="target", metricName="rmse").evaluate(preds)
        mae  = RegressionEvaluator(labelCol="target", metricName="mae").evaluate(preds)
        r2   = RegressionEvaluator(labelCol="target", metricName="r2").evaluate(preds)
        pdf = preds.toPandas()
        pdf = pdf[pdf["target"] != 0]
        mpe = float(np.mean(np.abs((pdf["target"] - pdf["prediction"]) / pdf["target"])) * 100)
        out = {"rmse": rmse, "mae": mae, "r2": r2, "mean_pct_error": mpe}
        logger.info("[%s] RMSE=%.3f  MAE=%.3f  R2=%.4f  MPE=%.2f%%",
                    name, rmse, mae, r2, mpe)
        return out

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    def load(self):
        self.model = PipelineModel.load(self.model_dir)
        return self

    def _last_window(self, ticker: str) -> pd.DataFrame:
        """Return the last `lag_days` rows of OHLCV for the ticker."""
        df = (self.spark.read.parquet(self.parquet_path)
              .filter(F.col("Ticker") == ticker)
              .orderBy("Date"))
        pdf = df.toPandas().tail(self.lag_days).reset_index(drop=True)
        if len(pdf) < self.lag_days:
            raise ValueError(f"Not enough history for {ticker}: have {len(pdf)} rows")
        return pdf

    def _row_to_feature_dict(self, history: pd.DataFrame) -> dict:
        """Convert a 30-row history into a single feature row for the model."""
        feats = {}
        # lag i means "i days ago" -> history[-i]
        for ind in self.indicators:
            series = history[ind].values
            for i in range(1, self.lag_days + 1):
                feats[f"{ind}_lag_{i}"] = float(series[-i])
        return feats

    def predict_future(self, ticker: str, num_days: int = 7,
                       noise_std: float = 0.01,
                       seed: Optional[int] = None) -> pd.DataFrame:
        """Iteratively forecast `num_days` future closes for a ticker."""
        if self.model is None:
            self.load()
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        history = self._last_window(ticker).copy()
        last_date = pd.to_datetime(history["Date"].iloc[-1])

        predictions = []
        for step in range(1, num_days + 1):
            feats = self._row_to_feature_dict(history)
            row_df = self.spark.createDataFrame([feats])
            pred = self.model.transform(row_df).select("prediction").collect()[0][0]
            # Add ~1% noise for realism (educational only)
            pred *= 1.0 + np.random.normal(0, noise_std)
            next_date = last_date + pd.tseries.offsets.BDay(step)

            predictions.append({"Date": next_date, "Predicted_Close": float(pred)})

            # Roll the window: append a synthetic row using prediction
            new_row = {
                "Date": next_date,
                "Open": pred,
                "High": pred,
                "Low": pred,
                "Close": pred,
                "Volume": int(history["Volume"].iloc[-1]),
                "Ticker": ticker,
            }
            # Keep only columns we use as indicators (+ Date/Ticker)
            history = pd.concat(
                [history, pd.DataFrame([new_row])],
                ignore_index=True
            ).tail(self.lag_days).reset_index(drop=True)

        return pd.DataFrame(predictions)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    f = SparkGBTForecaster()
    metrics = f.train()
    print("Metrics:", metrics)
    for ticker in ["AAPL", "MSFT"]:
        print(f"\n7-day forecast for {ticker}:")
        print(f.predict_future(ticker, 7))


if __name__ == "__main__":
    main()
