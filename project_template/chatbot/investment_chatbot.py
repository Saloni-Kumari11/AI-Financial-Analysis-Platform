"""
Task 6 - Basic chatbot template (DB + LLM, no ML predictions yet).

Use ai_prediction_chatbot.py for the full version with graphs and forecasts.
"""

import logging
from typing import Dict, List

import requests

from config.config import OLLAMA_HOST, OLLAMA_MODEL
from sql_interface.database_manager import DatabaseManager

logger = logging.getLogger(__name__)


class InvestmentChatbot:
    """Simple chatbot: routes between SQL lookups and LLM chat."""

    def __init__(self):
        self.db = DatabaseManager()
        self.history: List[Dict] = []

    # -------------------------------------------------------------- #
    def _llm(self, prompt: str) -> str:
        try:
            r = requests.post(
                f"{OLLAMA_HOST}/api/generate",
                json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
                timeout=60,
            )
            r.raise_for_status()
            return r.json().get("response", "").strip()
        except Exception as exc:  # noqa: BLE001
            return f"[LLM error: {exc}]"

    # -------------------------------------------------------------- #
    def respond(self, user_input: str) -> str:
        text = user_input.strip().lower()
        tickers = self.db.get_tickers()
        for t in tickers:
            if t.lower() in text:
                df = self.db.get_stock_data(t, days=10)
                return (f"Latest 10 days for {t}:\n"
                        f"{df[['date', 'close', 'rsi', 'volatility']].to_string(index=False)}")
        return self._llm(user_input)


def main():
    logging.basicConfig(level=logging.INFO)
    bot = InvestmentChatbot()
    print("Chatbot ready. Ctrl+C to quit.")
    while True:
        try:
            q = input("You: ")
        except (EOFError, KeyboardInterrupt):
            break
        print("Bot:", bot.respond(q))


if __name__ == "__main__":
    main()
