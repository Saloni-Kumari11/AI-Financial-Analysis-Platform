"""
Task 6 - AI Prediction Chatbot (Streamlit UI).

Reads pre-computed forecasts from data/forecasts.parquet so it never
needs to spin up Spark at runtime.

Run with:  streamlit run chatbot/ai_prediction_chatbot.py
"""

import io
import os
import re
import sys
import base64
import logging
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.config import OLLAMA_HOST, OLLAMA_MODEL, TICKERS, DATA_DIR
from sql_interface.database_manager import DatabaseManager

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------- #
# Intent detection
# --------------------------------------------------------------------- #
PREDICT_KEYWORDS = ("predict", "forecast", "future", "next", "tomorrow", "projection")
DATA_KEYWORDS    = ("show", "data", "history", "price", "tell me", "info", "about")


def detect_ticker(text: str, known: list) -> Optional[str]:
    text_up = text.upper()
    for t in known:
        if re.search(rf"\b{re.escape(t)}\b", text_up):
            return t
    return None


def detect_days(text: str, default: int = 7) -> int:
    m = re.search(r"(\d{1,3})\s*(day|days|d)\b", text.lower())
    if m:
        return min(max(int(m.group(1)), 1), 30)
    return default


def detect_intent(text: str) -> str:
    t = text.lower()
    if any(k in t for k in PREDICT_KEYWORDS):
        return "prediction"
    if any(k in t for k in DATA_KEYWORDS):
        return "data"
    return "chat"


# --------------------------------------------------------------------- #
# Plot helpers
# --------------------------------------------------------------------- #
def make_prediction_chart(history: pd.DataFrame, forecast: pd.DataFrame,
                          ticker: str) -> str:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(pd.to_datetime(history["date"]), history["close"],
            label="Historical Close", color="#1f77b4", linewidth=2)
    ax.plot(forecast["Date"], forecast["Predicted_Close"],
            label="Forecast", color="#ff7f0e", linewidth=2, linestyle="--", marker="o")
    ax.set_title(f"{ticker}: Last 30 days + {len(forecast)}-day Forecast")
    ax.set_ylabel("Price (USD)")
    ax.set_xlabel("Date")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# --------------------------------------------------------------------- #
# LLM
# --------------------------------------------------------------------- #
def call_ollama(prompt: str, context: str = "") -> str:
    system = (
        "You are an educational finance assistant. Be concise, accurate, "
        "and remind the user this is not financial advice."
    )
    full_prompt = f"{system}\n\nContext:\n{context}\n\nUser: {prompt}\nAssistant:"
    try:
        r = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": full_prompt, "stream": False},
            timeout=120,
        )
        r.raise_for_status()
        return r.json().get("response", "").strip() or "(empty response)"
    except Exception as exc:  # noqa: BLE001
        return f"⚠️ Couldn't reach Ollama at {OLLAMA_HOST}: {exc}"


# --------------------------------------------------------------------- #
# Chatbot core
# --------------------------------------------------------------------- #
class AIPredictionChatbot:
    def __init__(self):
        self.db = DatabaseManager()
        self.tickers = self.db.get_tickers() or TICKERS
        self._forecasts = None

    @property
    def forecasts(self) -> pd.DataFrame:
        """Load pre-computed forecasts from disk (no Spark at runtime)."""
        if self._forecasts is None:
            path = os.path.join(DATA_DIR, "forecasts.parquet")
            if not os.path.exists(path):
                raise FileNotFoundError(
                    "No forecasts cached. Run: python precompute_forecasts.py"
                )
            df = pd.read_parquet(path)
            df["Date"] = pd.to_datetime(df["Date"])
            self._forecasts = df
        return self._forecasts

    # -------------------------------------------------------------- #
    def handle(self, user_input: str) -> dict:
        intent = detect_intent(user_input)
        ticker = detect_ticker(user_input, self.tickers)
        days   = detect_days(user_input)

        if intent == "prediction":
            if not ticker:
                return {"text": f"Please specify a ticker. I know: {', '.join(self.tickers)}"}
            try:
                all_fc = self.forecasts
                forecast = (all_fc[all_fc["Ticker"] == ticker]
                            .head(days).reset_index(drop=True))
                if forecast.empty:
                    return {"text": f"❌ No cached forecast for {ticker}."}
                history = self.db.get_stock_data(ticker, days=30)
                chart = make_prediction_chart(history, forecast, ticker)
                text = (f"**{days}-day forecast for {ticker}:**\n\n"
                        f"{forecast[['Date','Predicted_Close']].to_markdown(index=False)}")
                return {"text": text, "image_b64": chart}
            except Exception as exc:  # noqa: BLE001
                return {"text": f"❌ Forecast failed for {ticker}: {exc}"}

        if intent == "data":
            if not ticker:
                return {"text": "Which ticker would you like data for?"}
            df = self.db.get_stock_data(ticker, days=10)
            text = (f"**Latest 10 trading days for {ticker}:**\n\n"
                    f"{df[['date','open','high','low','close','rsi']].to_markdown(index=False)}")
            return {"text": text}

        # General chat
        context = "Tickers tracked: " + ", ".join(self.tickers)
        return {"text": call_ollama(user_input, context)}


# --------------------------------------------------------------------- #
# Streamlit UI
# --------------------------------------------------------------------- #
def run_streamlit():
    st.set_page_config(page_title="AI Investment Chatbot", page_icon="💬")
    st.title("💬 AI Investment Chatbot")
    st.caption("Powered by Spark GBT + Llama 3.2 (Ollama). Educational use only.")

    if "bot" not in st.session_state:
        st.session_state.bot = AIPredictionChatbot()
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant",
             "content": "Hi! Try: *predict AAPL next 7 days*, *show TSLA*, or *what is RSI?*"}
        ]

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("image_b64"):
                st.image(base64.b64decode(msg["image_b64"]))

    prompt = st.chat_input("Ask anything...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                resp = st.session_state.bot.handle(prompt)
            st.markdown(resp["text"])
            if resp.get("image_b64"):
                st.image(base64.b64decode(resp["image_b64"]))
        st.session_state.messages.append({"role": "assistant", **resp})


if __name__ == "__main__":
    run_streamlit()