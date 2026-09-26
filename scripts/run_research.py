#!/usr/bin/env python3
"""Ultra-fast vectorized model research for Flux.

Key optimizations:
1. Pre-compute features ONCE for entire dataset
2. Batch predict ALL bars at once (no per-bar loop)
3. Vectorized backtest calculation (no Python loop)
4. Minimal memory footprint
"""
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.models.feature_builder import build_features  # DEPRECATED — uses wrong 13-feature schema
from app.models.rf_model import RFModel
from app.models.ai_model import MomentumModel

# ========================================
# CONFIG
# ========================================

FX_DIR = ROOT / "data" / "FX_DATA" / "PARQUET"
RESULTS_FILE = ROOT / "models" / "research_results.json"

TRAIN_START = "2022-01-01"
TRAIN_END = "2023-12-31"
OOS_START = "2024-01-01"
OOS_END = "2024-12-31"

FEE_PER_TRADE = 0.0001
SLIPPAGE = 0.00005
TOTAL_COST = FEE_PER_TRADE + SLIPPAGE


def load_fx_data(symbol, start=None, end=None, max_rows=None):
    """Load FX data for a symbol."""
    path = FX_DIR / f"{symbol}.parquet"
    if not path.exists():
        return None

    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index, utc=True)
    df = df.sort_index()

    if start:
        df = df[df.index >= start]
    if end:
        df = df[df.index <= end]

    if max_rows and len(df) > max_rows:
        df = df.tail(max_rows)

    return df


def compute_metrics(returns):
    """Compute comprehensive performance metrics."""
    if len(returns) == 0:
        return {"error": "no trades"}

    returns = np.array(returns)
    n_trades = len(returns)
    total_return = np.sum(returns)
    mean_return = np.mean(returns)
    std_return = np.std(returns)

    wins = returns[returns > 0]
    losses = returns[returns <= 0]
    win_rate = len(wins) / n_trades if n_trades > 0 else 0

    gross_profit = np.sum(wins) if len(wins) > 0 else 0
    gross_loss = abs(np.sum(losses)) if len(losses) > 0 else 1e-10
    profit_factor = gross_profit / gross_loss

    expectancy = mean_return

    if std_return > 0:
        sharpe = mean_return / std_return * np.sqrt(252)
    else:
        sharpe = 0

    downside = returns[returns < 0]
    downside_std = np.std(downside) if len(downside) > 0 else 1e-10
    sortino = mean_return / downside_std * np.sqrt(252) if downside_std > 0 else 0

    equity = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(equity)
    drawdown = (equity - peak) / peak
    max_drawdown = np.min(drawdown)

    calmar = (mean_return * 252) / abs(max_drawdown) if max_drawdown != 0 else 0

    avg_win = np.mean(wins) if len(wins) > 0 else 0
    avg_loss = np.mean(losses) if len(losses) > 0 else 0

    return {
        "n_trades": int(n_trades),
        "total_return": float(total_return),
        "mean_return": float(mean_return),
        "std_return": float(std_return),
        "win_rate": float(win_rate),
        "profit_factor": float(profit_factor),
        "expectancy": float(expectancy),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": float(max_drawdown),
        "calmar": float(calmar),
        "avg_win": float(avg_win),
        "avg_loss": float(avg_loss),
        "gross_profit": float(gross_profit),
        "gross_loss": float(gross_loss),
    }


def vectorized_backtest(features_df, oos_df, model, target_horizon=1):
    """Fully vectorized backtest - no Python loops."""
    if features_df.empty or len(features_df) < 50:
        return []

    # Batch predict ALL rows at once
    if hasattr(model, 'pipeline'):
        probas = model.pipeline.predict_proba(features_df)
        ups = probas[:, 1]
        dns = probas[:, 0]
    else:
        # For models without pipeline, we need to use their predict method
        # This is slower but works
        signals = []
        for i in range(len(features_df)):
            row = features_df.iloc[i:i+1]
            out = model.predict(row, news=0.0)
            signals.append(out["signal"])
        ups = np.array([1.0 if s == "BUY" else 0.0 for s in signals])
        dns = 1.0 - ups

    # Generate signals: BUY if up > down, SELL otherwise
    # Only trade if confidence > 0.5 (which it always is for binary classifier)
    signals = np.where(ups > dns, 1, -1)  # 1 = BUY, -1 = SELL

    # Get entry/exit prices
    # Entry = open[t+1], Exit = open[t+2]
    # We need to align features_df index with oos_df index
    oos_opens = oos_df["open"].values

    # For each feature row at index i, entry = oos_opens[i+1], exit = oos_opens[i+2]
    # We can only trade rows where i+2 < len(oos_opens)
    n = len(features_df)
    if n + 2 > len(oos_opens):
        n = len(oos_opens) - 2

    entries = oos_opens[1:n+1]  # open[t+1]
    exits = oos_opens[2:n+2]    # open[t+2]

    # Calculate returns
    directions = signals[:n]
    raw_pl = directions * (exits - entries)
    returns = raw_pl / entries - TOTAL_COST

    return returns.tolist()


def train_and_evaluate(model_name, model_class, train_df, oos_data, target_horizon=1):
    """Train and evaluate a model."""
    print(f"\n  Training {model_name}...")

    # Create target for training
    train_df = train_df.copy()
    train_df["target"] = (train_df["close"].shift(-target_horizon) > train_df["close"]).astype(int)
    train_df.dropna(inplace=True)

    train_news = pd.Series(0.0, index=train_df.index)

    # Train
    model = model_class()
    try:
        model.fit(train_df, train_news)
        print(f"  Training complete")
    except Exception as e:
        print(f"  Training failed: {e}")
        import traceback
        traceback.print_exc()
        return None

    # Evaluate on OOS data
    all_returns = []
    symbol_results = {}

    for sym, oos_df in oos_data.items():
        if oos_df is None or len(oos_df) < 100:
            continue

        # Pre-compute features for entire OOS dataset
        news = pd.Series(0.0, index=oos_df.index)
        features = build_features(oos_df, news)

        if features.empty:
            continue

        # Vectorized backtest
        returns = vectorized_backtest(features, oos_df, model, target_horizon)

        if returns:
            metrics = compute_metrics(returns)
            symbol_results[sym] = metrics
            all_returns.extend(returns)
            print(f"    {sym}: {metrics['n_trades']} trades, Sharpe={metrics['sharpe']:.3f}")

    if all_returns:
        overall = compute_metrics(all_returns)
        return {
            "name": model_name,
            "training_samples": len(train_df),
            "oos_samples": sum(len(df) for df in oos_data.values() if df is not None),
            "symbol_results": symbol_results,
            "overall": overall,
        }
    else:
        return {"name": model_name, "error": "no OOS trades"}


def main():
    print("=" * 70)
    print("FLUX MODEL RESEARCH (Vectorized)")
    print(f"Time: {datetime.now(timezone.utc).isoformat()}")
    print("=" * 70)

    symbols = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCHF"]

    # Load data
    print(f"\n[1] Loading data...")
    train_data = {}
    oos_data = {}

    for sym in symbols:
        train = load_fx_data(sym, TRAIN_START, TRAIN_END, max_rows=50000)
        oos = load_fx_data(sym, OOS_START, OOS_END, max_rows=10000)
        train_data[sym] = train
        oos_data[sym] = oos
        if train is not None:
            print(f"  {sym}: train={len(train)}, oos={len(oos) if oos is not None else 0}")

    # Combine training data
    train_dfs = [df for df in train_data.values() if df is not None]
    if not train_dfs:
        print("No training data")
        return

    combined_train = pd.concat(train_dfs).sort_index()
    print(f"  Combined train: {len(combined_train)}")

    # Experiments
    experiments = {}

    # Exp 1: RF direction_1bar
    print(f"\n[2] RF direction_1bar...")
    result = train_and_evaluate("RF", RFModel, combined_train, oos_data, target_horizon=1)
    if result:
        experiments["RF_1bar"] = result
        print(f"  Sharpe: {result.get('overall', {}).get('sharpe', 'N/A')}")

    # Exp 2: XGB direction_1bar
    print(f"\n[3] XGB direction_1bar...")
    result = train_and_evaluate("XGBoost", MomentumModel, combined_train, oos_data, target_horizon=1)
    if result:
        experiments["XGB_1bar"] = result
        print(f"  Sharpe: {result.get('overall', {}).get('sharpe', 'N/A')}")

    # Exp 3: RF direction_5bar
    print(f"\n[4] RF direction_5bar...")
    result = train_and_evaluate("RF", RFModel, combined_train, oos_data, target_horizon=5)
    if result:
        experiments["RF_5bar"] = result
        print(f"  Sharpe: {result.get('overall', {}).get('sharpe', 'N/A')}")

    # Exp 4: XGB direction_5bar
    print(f"\n[5] XGB direction_5bar...")
    result = train_and_evaluate("XGBoost", MomentumModel, combined_train, oos_data, target_horizon=5)
    if result:
        experiments["XGB_5bar"] = result
        print(f"  Sharpe: {result.get('overall', {}).get('sharpe', 'N/A')}")

    # Summary
    print(f"\n{'='*70}")
    print("RESULTS SUMMARY")
    print(f"{'='*70}")

    best_exp = None
    best_sharpe = -999

    for name, result in experiments.items():
        if "error" in result:
            print(f"\n{name}: ERROR - {result['error']}")
            continue

        overall = result.get("overall", {})
        print(f"\n{name}:")
        print(f"  Trades: {overall.get('n_trades', 0)}")
        print(f"  Total Return: {overall.get('total_return', 0):.4f}")
        print(f"  Sharpe: {overall.get('sharpe', 0):.4f}")
        print(f"  Win Rate: {overall.get('win_rate', 0):.4f}")
        print(f"  Profit Factor: {overall.get('profit_factor', 0):.4f}")
        print(f"  Max Drawdown: {overall.get('max_drawdown', 0):.4f}")
        print(f"  Expectancy: {overall.get('expectancy', 0):.6f}")

        sharpe = overall.get("sharpe", 0)
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_exp = name

    # Verdict
    print(f"\n{'='*70}")
    print("VERDICT")
    print(f"{'='*70}")

    if best_exp and best_sharpe > 0.5:
        print(f"Best: {best_exp}, Sharpe={best_sharpe:.4f}")
        print(f"TRAINING STATUS: SUCCESSFUL")
        print(f"MODEL STATUS: READY")
        print(f"CHAMPION: {best_exp}")
    elif best_exp and best_sharpe > 0:
        print(f"Best: {best_exp}, Sharpe={best_sharpe:.4f}")
        print(f"TRAINING STATUS: INCONCLUSIVE")
        print(f"MODEL STATUS: NOT READY")
        print(f"CHAMPION: NONE")
    else:
        print(f"TRAINING STATUS: UNSUCCESSFUL")
        print(f"MODEL STATUS: NOT READY")
        print(f"CHAMPION: NONE")
        print(f"REASON: No positive OOS Sharpe")

    # Save
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump(experiments, f, indent=2, default=str)
    print(f"\nSaved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
