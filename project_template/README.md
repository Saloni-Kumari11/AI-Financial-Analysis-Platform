# AI-Powered Financial Analysis Platform

End-to-end data engineering + ML system that:

1. Pulls 5 years of OHLCV from Yahoo Finance for 5 large-cap tickers
2. Computes technical indicators with **PySpark** (MA-7/30/90, RSI-14, volatility, daily return, Sharpe)
3. Persists results to **SQLite**
4. Trains a **Spark MLlib Gradient Boosted Trees** model to forecast prices 7 days ahead (150 lagged features)
5. Trains a **Random Forest** investment classifier (High / Medium / Low)
6. Exposes everything through a **Streamlit dashboard** and an **AI chatbot** backed by **Llama 3.2 via Ollama**

## Quick start

```bash
pip install -r requirements.txt
docker run -d --name ollama -p 11434:11434 ollama/ollama
docker exec -it ollama ollama pull llama3.2

python main.py --all                                # build everything
streamlit run dashboard/dashboard_app.py            # open dashboard
streamlit run chatbot/ai_prediction_chatbot.py     # open chatbot
```

See **[SETUP.md](SETUP.md)** for the full setup walkthrough.

## Project layout

```
project_template/
├── README.md / SETUP.md
├── requirements.txt
├── main.py                                # interactive pipeline orchestrator
│
├── config/config.py                       # paths, tickers, hyperparameters
├── data_collection/
│   ├── stock_downloader.py                # yfinance OHLCV -> CSV
│   └── sec_downloader.py                  # (optional) SEC 10-K stubs
├── preprocessing/
│   └── spark_preprocessor.py              # PySpark feature engineering
├── sql_interface/
│   └── database_manager.py                # SQLite schema + queries
├── ml_models/
│   ├── spark_gbt_forecaster.py            # 150-feature GBT regressor
│   └── investment_classifier.py           # 17-feature RandomForest
├── chatbot/
│   ├── investment_chatbot.py              # basic SQL+LLM bot
│   └── ai_prediction_chatbot.py           # full Streamlit chatbot (predictions + charts)
├── dashboard/dashboard_app.py             # 5-tab Streamlit dashboard
└── tests/test_pipeline.py                 # pytest suite
```

## Mapping to assignment tasks

| Task | Points | File(s) |
|------|--------|---------|
| 1 - Data Collection | 20 | `data_collection/stock_downloader.py` |
| 2 - PySpark Preprocessing | 30 | `preprocessing/spark_preprocessor.py` |
| 3 - SQLite Database | 15 | `sql_interface/database_manager.py` |
| 4 - GBT Forecaster | 35 | `ml_models/spark_gbt_forecaster.py` |
| 5 - Investment Classifier | 20 | `ml_models/investment_classifier.py` |
| 6 - AI Chatbot | 30 | `chatbot/ai_prediction_chatbot.py` |
| 7 - Dashboard | 20 | `dashboard/dashboard_app.py` |
| 8 - Tests | 10 | `tests/test_pipeline.py` |

## Key design notes

- **Lag features are built in three batches of 10** to avoid Spark's recursive plan stack-overflow when chaining 150 `withColumn` calls.
- **Train/val/test split is chronological per ticker** (80/10/10 by row order) so we don't leak future prices into training.
- **Forecast inference rolls the window**: each predicted close is appended back into the 30-day history, then features are re-derived for the next step. A small Gaussian noise term (1% σ) keeps consecutive forecast values from collapsing onto a flat line.
- **Composite score in the classifier** uses the assignment's weighted formula, normalised to roughly [0, 10] so the High/Medium/Low cutoffs of 7 / 4 are meaningful.
- **Chatbot intent detection** is regex-based for predictability (`predict`, `show`, etc.); free-form questions fall through to Llama 3.2.

## Disclaimer

Educational project. Stock predictions here are **not** investment advice.
