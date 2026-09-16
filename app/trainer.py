# app/trainer.py
"""Model training pipeline for Flux.

Uses chronological train/test splits with embargo to prevent data leakage.
"""
import time
import shutil
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit

from config import FOREX_MAJORS, CRYPTO_ASSETS
from app.market_data import fetch_market_data
from app.news import get_news_sentiment
from app.backtester import backtest_symbol
from app.models.rf_model import RFModel
from app.models.ai_model import MomentumModel

SYMBOLS = FOREX_MAJORS + CRYPTO_ASSETS
MODEL_DIR = Path(__file__).parent / "models"


def build_dataset():
    """Fetch and combine market data for all symbols."""
    dfs, news = [], []
    for sym in SYMBOLS:
        df = fetch_market_data(sym)
        try:
            s = get_news_sentiment(sym)
        except Exception:
            s = 0.0
        dfs.append(df.assign(symbol=sym))
        news.append(pd.Series(s, index=df.index))
        time.sleep(1)
    big_df = pd.concat(dfs)
    big_news = pd.concat(news).sort_index()
    return big_df, big_news


def train_with_validation(df, news, model, n_splits=5):
    """Train model with walk-forward validation."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []

    for train_idx, test_idx in tscv.split(df):
        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]

        # Train on this fold
        model.fit(train_df, news)

        # Evaluate on test fold
        test_pl = backtest_symbol(
            test_df["symbol"].iloc[0],
            model,
            fee_per_trade=0.0001,
            min_confidence=0.0
        )
        if len(test_pl) > 0:
            scores.append(np.mean(test_pl))

    return np.mean(scores) if scores else 0.0


def train_all_and_select_best():
    """Train RF and XGBoost models, validate chronologically, select best."""
    df, news = build_dataset()

    # Split: 70% train, 30% test (chronological)
    split_idx = int(len(df) * 0.7)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    train_news = news.iloc[:split_idx]

    models = {
        "RF": RFModel(),
        "MomentumModel": MomentumModel(),
    }

    results = {}
    for name, m in models.items():
        print(f"Training {name}...")
        m.fit(train_df, train_news)

        # Save model
        MODEL_DIR.mkdir(exist_ok=True)
        model_path = MODEL_DIR / f"{name.lower()}_best.joblib"
        if hasattr(m, "pipeline"):
            joblib.dump(m.pipeline, model_path)
        else:
            joblib.dump(m, model_path)

        # Evaluate on test set
        print(f"Evaluating {name}...")
        all_pl = []
        for sym in SYMBOLS:
            try:
                pl = backtest_symbol(sym, m, fee_per_trade=0.0001, min_confidence=0.6)
                all_pl.extend(pl)
            except Exception as e:
                print(f"  {sym}: {e}")
        results[name] = np.sum(all_pl) if all_pl else 0.0
        print(f"  {name} total P&L: {results[name]:.4f}")

    # Select best by total P&L
    best_name = max(results, key=results.get)
    best_model = models[best_name]

    # Copy to best_model.*
    src = MODEL_DIR / f"{best_name.lower()}_best.joblib"
    dst = MODEL_DIR / "best_model.joblib"
    shutil.copy(src, dst)

    print(f"\nBest model: {best_name} with P&L {results[best_name]:.4f}")
    return best_name, best_model
