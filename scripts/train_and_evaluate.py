#!/usr/bin/env python3
"""ACTUAL MODEL TRAINING AND EVALUATION FOR FLUX — EFFICIENT VECTORIZED VERSION.

Key optimization: batch prediction instead of bar-by-bar.
- Pre-computes features ONCE for full OOS window
- Runs predict_proba on entire feature matrix at once
- Vectorized signal/return computation

This reduces OOS eval from O(n²) to O(n).
"""
import sys
import json
import time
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
RESULTS_FILE = ROOT / "models" / "training_results.json"

# Sample sizes
MAX_TRAIN_SAMPLES = 50000
MAX_OOS_SAMPLES = 10000

# Periods
TRAIN_START = "2023-01-01"
TRAIN_END = "2023-12-31"
OOS_START = "2024-06-01"
OOS_END = "2024-12-31"

# Costs
FEE_PER_TRADE = 0.0001
SLIPPAGE = 0.00005
TOTAL_COST = FEE_PER_TRADE + SLIPPAGE

# Target: next-bar direction
HORIZON = 1


def log(msg):
    print(msg, flush=True)


def load_fx_data(symbol, start=None, end=None, max_rows=None):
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


def prepare_dataset(symbol, start, end, max_rows=None):
    df = load_fx_data(symbol, start, end, max_rows)
    if df is None or len(df) < 100:
        return None
    df["target"] = (df["close"].shift(-HORIZON) > df["close"]).astype(int)
    df.dropna(inplace=True)
    return df


def compute_metrics(returns, name=""):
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


def train_and_evaluate_model(name, model_class, train_data_dict, oos_data_dict):
    log(f"\n{'='*60}")
    log(f"Training: {name}")
    log(f"{'='*60}")

    train_dfs = []
    for sym, df in train_data_dict.items():
        if df is not None:
            train_dfs.append(df)
            log(f"  Train {sym}: {len(df)} rows")

    if not train_dfs:
        log("  No training data")
        return None

    combined_train = pd.concat(train_dfs).sort_index()
    train_news = pd.Series(0.0, index=combined_train.index)
    log(f"  Total training: {len(combined_train)} samples")

    # Train
    t0 = time.time()
    model = model_class()
    try:
        model.fit(combined_train, train_news)
        log(f"  Training done in {time.time()-t0:.1f}s")
    except Exception as e:
        log(f"  Training failed: {e}")
        return None

    # Efficient OOS: batch predict for each symbol
    all_returns = []
    symbol_results = {}

    for sym, df in oos_data_dict.items():
        if df is None:
            continue

        log(f"  OOS {sym}: {len(df)} rows")
        t0 = time.time()

        # Build features for the full OOS window at once
        oos_news = pd.Series(0.0, index=df.index)
        feats = build_features(df, oos_news)

        if feats.empty:
            log(f"  No features for {sym}")
            continue

        # Batch predict_proba — single call
        proba = model.pipeline.predict_proba(feats)

        # Vectorized signal determination
        # proba[:, 1] = up prob, proba[:, 0] = down prob
        signals = np.where(proba[:, 1] > proba[:, 0], 1, -1)  # 1=BUY, -1=SELL

        # Get opens aligned with features
        opens = df["open"].values
        # feats.index gives us the valid rows in df
        valid_positions = [df.index.get_loc(ts) for ts in feats.index]

        # Compute returns: for each valid position i, entry=opens[i+1], exit=opens[i+2]
        # Filter positions where i+2 < len(df)
        valid_mask = np.array([p + 2 < len(df) for p in valid_positions])
        signals = signals[valid_mask]
        positions = np.array(valid_positions)[valid_mask]

        entries = opens[positions + 1]
        exits = opens[positions + 2]

        raw_pl = signals * (exits - entries)
        returns = raw_pl / entries - TOTAL_COST

        returns_list = returns.tolist()
        elapsed = time.time() - t0
        log(f"  OOS {sym} done in {elapsed:.2f}s")

        if returns_list:
            metrics = compute_metrics(returns_list, sym)
            symbol_results[sym] = metrics
            all_returns.extend(returns_list)
            log(f"  {sym}: {metrics['n_trades']} trades, Sharpe={metrics['sharpe']:.3f}, "
                f"Win={metrics['win_rate']:.2f}, PF={metrics['profit_factor']:.2f}, "
                f"MDD={metrics['max_drawdown']:.4f}")

    if all_returns:
        overall = compute_metrics(all_returns, "OVERALL")
        return {
            "name": name,
            "training_samples": len(combined_train),
            "training_start": str(combined_train.index.min()),
            "training_end": str(combined_train.index.max()),
            "oos_samples": sum(len(df) for df in oos_data_dict.values() if df is not None),
            "oos_start": OOS_START,
            "oos_end": OOS_END,
            "symbol_results": symbol_results,
            "overall": overall,
        }
    else:
        return {"name": name, "error": "No OOS trades generated"}


def main():
    log("="*70)
    log("FLUX MODEL TRAINING AND EVALUATION — VECTORIZED")
    log(f"Time: {datetime.now(timezone.utc).isoformat()}")
    log("="*70)

    symbols = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCHF"]

    # Load training data
    log(f"\n[1] Loading training data ({TRAIN_START} to {TRAIN_END})...")
    train_data = {}
    for sym in symbols:
        df = prepare_dataset(sym, TRAIN_START, TRAIN_END, MAX_TRAIN_SAMPLES)
        train_data[sym] = df
        if df is not None:
            log(f"  {sym}: {len(df)} rows")

    # Load OOS data
    log(f"\n[2] Loading OOS data ({OOS_START} to {OOS_END})...")
    oos_data = {}
    for sym in symbols:
        df = prepare_dataset(sym, OOS_START, OOS_END, MAX_OOS_SAMPLES)
        oos_data[sym] = df
        if df is not None:
            log(f"  {sym}: {len(df)} rows")

    # Train and evaluate
    log("\n[3] Training and evaluating models...")
    models_to_test = {
        "RandomForest": RFModel,
        "XGBoost": MomentumModel,
    }

    results = {}
    for name, cls in models_to_test.items():
        result = train_and_evaluate_model(name, cls, train_data, oos_data)
        if result:
            results[name] = result

    # Comparison
    log(f"\n{'='*70}")
    log("MODEL COMPARISON")
    log(f"{'='*70}")

    best_name = None
    best_sharpe = -999

    for name, result in results.items():
        if "error" in result:
            log(f"\n{name}: ERROR - {result['error']}")
            continue
        o = result.get("overall", {})
        log(f"\n{name}:")
        log(f"  Training: {result['training_samples']} samples ({result['training_start'][:10]} to {result['training_end'][:10]})")
        log(f"  OOS: {result['oos_samples']} samples ({result['oos_start']} to {result['oos_end']})")
        log(f"  Trades: {o.get('n_trades', 0)}")
        log(f"  Total Return: {o.get('total_return', 0):.4f}")
        log(f"  Sharpe: {o.get('sharpe', 0):.4f}")
        log(f"  Sortino: {o.get('sortino', 0):.4f}")
        log(f"  Win Rate: {o.get('win_rate', 0):.4f}")
        log(f"  Profit Factor: {o.get('profit_factor', 0):.4f}")
        log(f"  Max Drawdown: {o.get('max_drawdown', 0):.4f}")
        log(f"  Calmar: {o.get('calmar', 0):.4f}")
        log(f"  Avg Win: {o.get('avg_win', 0):.6f}")
        log(f"  Avg Loss: {o.get('avg_loss', 0):.6f}")
        log(f"  Expectancy: {o.get('expectancy', 0):.6f}")

        # Per-symbol
        for sym, m in result.get("symbol_results", {}).items():
            log(f"  {sym}: trades={m['n_trades']}, Sharpe={m['sharpe']:.3f}, "
                f"Win={m['win_rate']:.2f}, PF={m['profit_factor']:.2f}")

        sharpe = o.get("sharpe", -999)
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_name = name

    # Verdict
    log(f"\n{'='*70}")
    log("VERDICT")
    log(f"{'='*70}")

    if best_name and best_sharpe > 0:
        log(f"Champion: {best_name} (Sharpe={best_sharpe:.4f})")
        log(f"TRAINING STATUS: {'SUCCESSFUL' if best_sharpe > 0.5 else 'INCONCLUSIVE'}")
        log(f"MODEL STATUS: {'READY' if best_sharpe > 0.5 else 'NOT READY'}")
        log(f"CHAMPION: {best_name if best_sharpe > 0.5 else 'NONE'}")
    else:
        log("TRAINING STATUS: UNSUCCESSFUL")
        log("MODEL STATUS: NOT READY")
        log("CHAMPION: NONE")
        log("REASON: No model achieved positive OOS Sharpe")

    # Save results
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2, default=str)
    log(f"\nResults saved to: {RESULTS_FILE}")
    return results


if __name__ == "__main__":
    main()
