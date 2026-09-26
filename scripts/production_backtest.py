#!/usr/bin/env python3

"""
NekoAITrader Production Backtest
Uses the canonical feature pipeline from app.models.features
to ensure backtest features match production features exactly.
"""

import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.models.features import build_features, build_panel, FEATURE_NAMES

# ================================
# DATA LOADING
# ================================

def load_fx_data():
    """Load FX parquet data. Uses the DATA_DIR from config if available, else falls back to ROOT/data."""
    try:
        from config import DATA_DIR
        fx_dir = DATA_DIR / "PARQUET" if DATA_DIR else ROOT / "data/FX_DATA/PARQUET"
    except Exception:
        fx_dir = ROOT / "data/FX_DATA/PARQUET"

    frames = []
    for f in fx_dir.glob("*.parquet"):
        sym = f.stem
        df = pd.read_parquet(f)
        df.index = pd.to_datetime(df.index, utc=True)
        df["symbol"] = sym
        frames.append(df)
    if not frames:
        raise RuntimeError("No FX parquet files found")
    df = pd.concat(frames).sort_index()
    return df


# ================================
# BACKTEST ENGINE
# ================================

def run_backtest(models, horizon, top_pct):
    """Run backtest using canonical 19 features from app.models.features."""

    panel = load_fx_data()

    # Build canonical features for all symbols
    # For backtest we need cs_momentum computed across the panel
    symbol_dfs = {}
    for sym in panel["symbol"].unique():
        sym_data = panel[panel["symbol"] == sym].copy()
        sym_data = sym_data.drop(columns=["symbol"])
        if len(sym_data) >= 500:
            symbol_dfs[sym] = sym_data

    if not symbol_dfs:
        return {"error": "insufficient data for backtest"}, np.array([])

    panel = build_panel(symbol_dfs)

    panel["target_return"] = panel["close"].shift(-horizon) / panel["close"] - 1
    panel = panel.dropna(subset=FEATURE_NAMES + ["target_return"])

    # Use the canonical 19 features (from the panel, excluding symbol/target)
    features = [c for c in panel.columns if c not in {"target_return", "symbol"}]

    preds = []

    for i in range(len(panel)):
        row = panel.iloc[i]

        regime = int(row["vol_regime"])

        if regime not in models:
            preds.append(0)
            continue

        model = models[regime]

        X = row[features].values.reshape(1, -1)

        try:
            pred = model.predict(X)[0]
        except Exception:
            pred = 0

        preds.append(pred)

    preds = np.array(preds)

    # Signal filtering
    if np.all(preds == 0):
        return {
            "error": "model produced zero predictions",
            "trades": 0
        }, np.array([])

    threshold = np.percentile(np.abs(preds), 100*(1-top_pct))
    signals = np.where(np.abs(preds) >= threshold, np.sign(preds), 0)

    # Execute trades
    trades = []
    equity = [1.0]

    for i, sig in enumerate(signals):
        if sig == 0:
            continue

        ret = panel.iloc[i]["target_return"] * sig
        trades.append(ret)
        equity.append(equity[-1]*(1+ret))

    equity = np.array(equity)
    trades = np.array(trades)

    if len(trades) == 0:
        result = {
            "error": "no trades executed",
            "trades": 0,
            "win_rate": 0,
            "avg_return": 0,
            "total_return": 0,
            "max_drawdown": 0,
            "sharpe": 0
        }
        return result, np.array([])

    wins = np.sum(trades > 0)
    sharpe = np.mean(trades)/(np.std(trades)+1e-9)*math.sqrt(252)

    result = {
        "trades": int(len(trades)),
        "win_rate": float(wins/len(trades)),
        "avg_return": float(np.mean(trades)),
        "total_return": float(equity[-1]-1),
        "max_drawdown": float(np.min(equity/np.maximum.accumulate(equity)-1)),
        "sharpe": float(sharpe)
    }

    return result, trades


# ================================
# MONTE CARLO
# ================================

def monte_carlo(trades, runs=500):
    if trades is None or len(trades) == 0:
        return {
            "mc_median_return": 0,
            "mc_worst_return": 0,
            "mc_best_return": 0
        }

    curves = []
    for _ in range(runs):
        shuffled = np.random.permutation(trades)
        equity = np.cumprod(1 + shuffled)
        if len(equity) == 0:
            continue
        curves.append(equity[-1])

    curves = np.array(curves)

    return {
        "mc_median_return": float(np.median(curves)-1),
        "mc_worst_return": float(np.min(curves)-1),
        "mc_best_return": float(np.max(curves)-1)
    }


# ================================
# MAIN
# ================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", default="models/production/fx_regime_models.joblib")
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--top-pct", type=float, default=0.1)
    parser.add_argument("--output", default="models/production/backtest_report.json")

    args = parser.parse_args()

    print("Loading models...")
    bundle = joblib.load(args.model)
    models = bundle["models"]

    print("Running backtest...")
    result, trades = run_backtest(models, args.horizon, args.top_pct)

    mc = monte_carlo(trades)
    result.update(mc)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))
    print(f"\nSaved report -> {args.output}")

if __name__ == "__main__":
    main()
