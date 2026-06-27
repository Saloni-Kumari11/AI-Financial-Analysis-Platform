"""
Task 5 - Investment classifier.

Aggregates per-ticker indicators into a 17-feature vector, computes a
composite 0-10 score, derives a High/Medium/Low label, and trains a
sklearn RandomForestClassifier.
"""

import os
import logging
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split

from config.config import (
    PROCESSED_PARQUET, CLASSIFIER_MODEL_PATH,
    CLASSIFIER_PARAMS, SCORE_HIGH, SCORE_MEDIUM,
)

logger = logging.getLogger(__name__)


FEATURE_NAMES = [
    "total_return", "return_7d", "return_30d",
    "avg_rsi", "current_rsi", "rsi_volatility",
    "avg_volatility", "current_volatility",
    "sharpe_ratio", "avg_sharpe",
    "ma7_vs_ma30", "ma30_vs_ma90",
    "price_vs_ma30", "price_vs_ma90",
    "avg_volume", "current_price", "max_drawdown",
]


# --------------------------------------------------------------------- #
def _safe_div(a, b):
    if b in (0, None):
        return 0.0
    try:
        if np.isnan(b):
            return 0.0
    except (TypeError, ValueError):
        pass
    return a / b


def extract_features(df: pd.DataFrame) -> Dict[str, float]:
    """Aggregate a single ticker's history into 17 features."""
    df = df.sort_values("date").reset_index(drop=True)
    close = np.asarray(df["close"].astype(float).to_numpy(), dtype=float)
    if len(close) < 30:
        raise ValueError("Need at least 30 rows for feature extraction")

    total_return = (close[-1] - close[0]) / close[0]
    return_7d  = (close[-1] - close[-7])  / close[-7]
    return_30d = (close[-1] - close[-30]) / close[-30]

    rsi = np.asarray(df["rsi"].astype(float).to_numpy(), dtype=float)
    vol = np.asarray(df["volatility"].astype(float).to_numpy(), dtype=float)
    sharpe = np.asarray(df["sharpe_ratio"].astype(float).to_numpy(), dtype=float)
    ma7 = float(df["ma_7"].astype(float).iloc[-1])
    ma30 = float(df["ma_30"].astype(float).iloc[-1])
    ma90 = float(df["ma_90"].astype(float).iloc[-1])
    price = float(close[-1])

    rolling_max = pd.Series(close).cummax().to_numpy()
    drawdown = (close - rolling_max) / rolling_max
    max_dd = float(np.min(drawdown))

    return {
        "total_return": float(total_return),
        "return_7d": float(return_7d),
        "return_30d": float(return_30d),
        "avg_rsi": float(np.nanmean(rsi)),
        "current_rsi": float(rsi[-1]),
        "rsi_volatility": float(np.nanstd(rsi)),
        "avg_volatility": float(np.nanmean(vol)),
        "current_volatility": float(vol[-1]),
        "sharpe_ratio": float(sharpe[-1]),
        "avg_sharpe": float(np.nanmean(sharpe)),
        "ma7_vs_ma30": float(_safe_div(ma7 - ma30, ma30)),
        "ma30_vs_ma90": float(_safe_div(ma30 - ma90, ma90)),
        "price_vs_ma30": float(_safe_div(price - ma30, ma30)),
        "price_vs_ma90": float(_safe_div(price - ma90, ma90)),
        "avg_volume": float(np.nanmean(df["volume"].astype(float).to_numpy())),
        "current_price": float(price),
        "max_drawdown": max_dd,
    }


def compute_score(feats: Dict[str, float]) -> float:
    """Composite 0-10 score (assignment formula)."""
    total_return_score = np.clip((feats["total_return"] + 0.5) * 10, 0, 10)
    trend_score        = np.clip((feats["ma7_vs_ma30"] + 0.1) * 50 +
                                 (feats["ma30_vs_ma90"] + 0.1) * 50, 0, 10)
    rsi_score          = np.clip(10 - abs(feats["current_rsi"] - 50) / 5, 0, 10)
    vol_score          = np.clip(10 - feats["current_volatility"] * 200, 0, 10)
    sharpe_score       = np.clip((feats["sharpe_ratio"] + 0.5) * 10, 0, 10)

    score = (total_return_score * 0.30 +
             trend_score        * 0.20 +
             rsi_score          * 0.15 +
             vol_score          * 0.15 +
             sharpe_score       * 0.20)
    return float(np.clip(score, 0, 10))


def label_from_score(score: float) -> str:
    if score >= SCORE_HIGH:
        return "High"
    if score >= SCORE_MEDIUM:
        return "Medium"
    return "Low"


# --------------------------------------------------------------------- #
class InvestmentClassifier:
    def __init__(self, model_path: str = CLASSIFIER_MODEL_PATH):
        self.model_path = model_path
        self.model: Optional[RandomForestClassifier] = None

    # -------------------------------------------------------------- #
    def _build_dataset(self, parquet_path: str) -> pd.DataFrame:
        df = pd.read_parquet(parquet_path)
        df.columns = [c.lower() for c in df.columns]
        rows = []
        for ticker, group in df.groupby("ticker"):
            group = group.sort_values("date").reset_index(drop=True)
            window_size = 252
            step = 30
            for end in range(window_size, len(group), step):
                window = group.iloc[end - window_size:end]
                try:
                    feats = extract_features(window)
                except Exception:  # noqa: BLE001
                    continue
                score = compute_score(feats)
                feats["score"] = score
                feats["label"] = label_from_score(score)
                feats["ticker"] = ticker
                rows.append(feats)

        df_out = pd.DataFrame(rows)
        # Force plain numpy dtypes so sklearn's train_test_split is happy
        for col in FEATURE_NAMES:
            if col in df_out.columns:
                df_out[col] = pd.to_numeric(df_out[col], errors="coerce").astype(float)
        return df_out

    # -------------------------------------------------------------- #
    def train(self, parquet_path: str = PROCESSED_PARQUET) -> dict:
        ds = self._build_dataset(parquet_path)
        if ds.empty:
            raise RuntimeError("Empty training dataset")

        X = ds[FEATURE_NAMES].to_numpy(dtype=float)
        y = ds["label"].to_numpy()

        try:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
        except ValueError:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

        self.model = RandomForestClassifier(**CLASSIFIER_PARAMS)
        self.model.fit(X_tr, y_tr)
        y_pred = self.model.predict(X_te)
        acc = accuracy_score(y_te, y_pred)
        report = classification_report(y_te, y_pred, output_dict=True, zero_division=0)
        logger.info("Classifier accuracy = %.3f", acc)

        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump({"model": self.model, "features": FEATURE_NAMES}, self.model_path)
        logger.info("Saved classifier -> %s", self.model_path)

        return {"accuracy": acc, "report": report, "samples": len(ds)}

    def load(self):
        bundle = joblib.load(self.model_path)
        self.model = bundle["model"]
        return self

    # -------------------------------------------------------------- #
    def classify_all(self, parquet_path: str = PROCESSED_PARQUET) -> pd.DataFrame:
        """Score and label every ticker using its most recent year."""
        df = pd.read_parquet(parquet_path)
        df.columns = [c.lower() for c in df.columns]
        results = []
        for ticker, group in df.groupby("ticker"):
            window = group.sort_values("date").tail(252)
            feats = extract_features(window)
            score = compute_score(feats)
            label = label_from_score(score)
            ml_label = None
            if self.model is not None:
                X = np.array([[feats[k] for k in FEATURE_NAMES]], dtype=float)
                ml_label = self.model.predict(X)[0]
            results.append({
                "ticker": ticker, "score": round(score, 2),
                "rule_label": label, "ml_label": ml_label,
                **{k: round(feats[k], 4) for k in FEATURE_NAMES},
            })
        return pd.DataFrame(results).sort_values("score", ascending=False).reset_index(drop=True)


def main():
    logging.basicConfig(level=logging.INFO)
    clf = InvestmentClassifier()
    metrics = clf.train()
    print("Metrics:", metrics)
    clf.load()
    print(clf.classify_all()[["ticker", "score", "rule_label", "ml_label"]])


if __name__ == "__main__":
    main()