"""
Pipeline orchestrator with an interactive menu.

Usage:
    python main.py           # interactive menu
    python main.py --all     # run end-to-end non-interactively
"""

import argparse
import logging
import os
import subprocess
import sys


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


# --------------------------------------------------------------------- #
def step_collect():
    from data_collection.stock_downloader import StockDownloader
    return StockDownloader().download_all()


def step_preprocess():
    from preprocessing.spark_preprocessor import SparkPreprocessor
    return SparkPreprocessor().run()


def step_database():
    from sql_interface.database_manager import DatabaseManager
    return DatabaseManager().load_from_parquet()


def step_train_models():
    from ml_models.spark_gbt_forecaster import SparkGBTForecaster
    from ml_models.investment_classifier import InvestmentClassifier
    metrics_gbt = SparkGBTForecaster().train()
    metrics_clf = InvestmentClassifier().train()
    return {"gbt": metrics_gbt, "classifier": metrics_clf}


def step_chatbot():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "chatbot", "ai_prediction_chatbot.py")
    subprocess.run(["streamlit", "run", path], check=False)


def step_dashboard():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "dashboard", "dashboard_app.py")
    subprocess.run(["streamlit", "run", path], check=False)


# --------------------------------------------------------------------- #
MENU = """
==========================================================
  AI-Powered Financial Analysis Platform
==========================================================
  1. Data Collection      (yfinance -> CSVs)
  2. Preprocessing        (PySpark -> Parquet)
  3. Database Setup       (Parquet -> SQLite)
  4. Train ML Models      (GBT + Classifier)
  5. Run Chatbot          (Streamlit)
  6. Run Dashboard        (Streamlit)
  7. Run ALL steps 1-4
  0. Exit
==========================================================
"""


def interactive():
    actions = {
        "1": step_collect,
        "2": step_preprocess,
        "3": step_database,
        "4": step_train_models,
        "5": step_chatbot,
        "6": step_dashboard,
        "7": lambda: [step_collect(), step_preprocess(),
                      step_database(), step_train_models()],
    }
    while True:
        print(MENU)
        choice = input("Select> ").strip()
        if choice == "0":
            break
        fn = actions.get(choice)
        if fn is None:
            print("Invalid option.")
            continue
        try:
            result = fn()
            print(f"\n[OK] Step finished.\nResult: {result}\n")
        except Exception as exc:  # noqa: BLE001
            logging.exception("Step failed: %s", exc)


def main():
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="Run steps 1-4 non-interactively")
    args = parser.parse_args()

    if args.all:
        step_collect()
        step_preprocess()
        step_database()
        step_train_models()
    else:
        interactive()


if __name__ == "__main__":
    main()
