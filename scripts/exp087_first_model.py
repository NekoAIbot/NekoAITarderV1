#!/usr/bin/env python3
"""EXP-087: First supervised model — Logistic Regression for 3-day direction.

Uses features derived from 86 prior experiments:
- ATR-normalized displacement (strongest predictor)
- Volatility percentile
- Trend state
- Cross-pair divergence (EURUSD/USDJPY)
- Recent returns

Target: 3-day EURUSD return direction (up/down)

Model: Logistic Regression (CPU-efficient, interpretable)

Validation: walk-forward (6 periods)

Baselines:
- Random
- Previous-return (momentum)
- Buy-and-hold

Economic gate: does prediction produce positive expectancy after costs?
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from app.execution_model import ExecutionModel, Side

JPY_SYMBOLS = {"USDJPY", "EURJPY", "GBPJPY"}
def get_exec(symbol):
    if symbol in JPY_SYMBOLS:
        return ExecutionModel(spread=0.006, slippage=0.003)
    return ExecutionModel(spread=0.00006, slippage=0.00003)

def load_fx_daily(symbol="EURUSD", start="2019-01-01", end="2024-12-31"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    if not p.exists():
        raise FileNotFoundError(f"Data not found: {p}")
    df = pd.read_parquet(p)
    df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    return df[(df.index >= start) & (df.index <= end)].dropna()

def build_features(df_eurusd, df_usdjpy=None):
    """Build feature matrix from prior research findings."""
    close = df_eurusd["close"]
    high = df_eurusd["high"]
    low = df_eurusd["low"]

    # ATR(14)
    tr = pd.concat([
        high - low,
        abs(high - close.shift(1)),
        abs(low - close.shift(1))
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    # Feature 1: ATR-normalized displacement from SMA(20)
    sma20 = close.rolling(20).mean()
    disp = (close - sma20) / atr

    # Feature 2: Volatility percentile (60-day)
    vol = close.pct_change().rolling(60).std()
    vol_pct = vol.rolling(120).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])

    # Feature 3: Trend state (close vs SMA50)
    sma50 = close.rolling(50).mean()
    trend = (close > sma50).astype(float)

    # Feature 4: Recent returns
    ret1 = close.pct_change(1)
    ret5 = close.pct_change(5)

    # Feature 5: Cross-pair divergence (EURUSD/USDJPY)
    if df_usdjpy is not None:
        common_idx = df_eurusd.index.intersection(df_usdjpy.index)
        e = df_eurusd.loc[common_idx, "close"]
        u = df_usdjpy.loc[common_idx, "close"]
        spread_eu = np.log(e / u)
        spread_sma = spread_eu.rolling(60).mean()
        spread_std = spread_eu.rolling(60).std()
        cross_disp = ((spread_eu - spread_sma) / spread_std).reindex(df_eurusd.index)
    else:
        cross_disp = pd.Series(0.0, index=df_eurusd.index)

    features = pd.DataFrame({
        "atr_disp": disp,
        "vol_pct": vol_pct,
        "trend": trend,
        "ret1": ret1,
        "ret5": ret5,
        "cross_disp": cross_disp,
    })

    # Target: 3-day future return direction
    target = (close.shift(-3) > close).astype(int)
    target.name = "target"

    return features, target

def run_walk_forward(features, target, n_periods=6, min_train=200):
    """Walk-forward validation."""
    n = len(features)
    period_size = (n - min_train) // n_periods

    results = []
    for p in range(n_periods):
        train_end = min_train + p * period_size
        test_start = train_end
        test_end = min(test_start + period_size, n)

        if test_end <= test_start:
            continue

        X_train = features.iloc[:train_end].dropna()
        y_train = target.loc[X_train.index].dropna()

        X_test = features.iloc[test_start:test_end].dropna()
        y_test = target.loc[X_test.index].dropna()

        if len(X_train) < 50 or len(X_test) < 20:
            continue

        # Train model
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X_train.values, y_train.values)

        # Predict
        y_pred = model.predict(X_test.values)
        y_prob = model.predict_proba(X_test.values)[:, 1]

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        ll = log_loss(y_test, y_prob)
        try:
            auc = roc_auc_score(y_test, y_prob)
        except ValueError:
            auc = 0.5

        # Baseline: previous-return (momentum)
        mom_pred = (X_test["ret1"] > 0).astype(int)
        mom_acc = accuracy_score(y_test, mom_pred)

        # Baseline: always predict up (majority class)
        maj_pred = np.ones(len(y_test))
        maj_acc = accuracy_score(y_test, maj_pred)

        # Random baseline
        rand_pred = np.random.RandomState(42 + p).randint(0, 2, len(y_test))
        rand_acc = accuracy_score(y_test, rand_pred)

        results.append({
            "period": p + 1,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "lr_accuracy": acc,
            "lr_log_loss": ll,
            "lr_auc": auc,
            "momentum_acc": mom_acc,
            "majority_acc": maj_acc,
            "random_acc": rand_acc,
        })

    return results

def main():
    print("=" * 70)
    print("EXP-087: First Supervised Model — Logistic Regression")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    usdjpy = load_fx_daily("USDJPY")

    print(f"\nEURUSD: {len(eurusd)} daily bars")
    print(f"USDJPY: {len(usdjpy)} daily bars")

    features, target = build_features(eurusd, usdjpy)
    print(f"\nFeatures shape: {features.shape}")
    print(f"Target distribution: {target.value_counts().to_dict()}")

    # Walk-forward
    print("\n" + "=" * 70)
    print("WALK-FORWARD VALIDATION")
    print("=" * 70)
    results = run_walk_forward(features, target, n_periods=6)

    if results:
        df_results = pd.DataFrame(results)
        print(f"\n{'Period':>8} | {'LR Acc':>8} | {'LR AUC':>8} | {'Mom Acc':>8} | {'Maj Acc':>8} | {'Rnd Acc':>8}")
        print(f"{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}")
        for _, row in df_results.iterrows():
            print(f"{int(row['period']):>8} | {row['lr_accuracy']:>8.4f} | {row['lr_auc']:>8.4f} | {row['momentum_acc']:>8.4f} | {row['majority_acc']:>8.4f} | {row['random_acc']:>8.4f}")

        # Summary
        print(f"\nSummary:")
        print(f"  LR mean accuracy: {df_results['lr_accuracy'].mean():.4f}")
        print(f"  LR mean AUC: {df_results['lr_auc'].mean():.4f}")
        print(f"  Momentum mean accuracy: {df_results['momentum_acc'].mean():.4f}")
        print(f"  Majority mean accuracy: {df_results['majority_acc'].mean():.4f}")
        print(f"  Random mean accuracy: {df_results['random_acc'].mean():.4f}")

        # Does LR beat baselines?
        beats_mom = (df_results['lr_accuracy'] > df_results['momentum_acc']).sum()
        beats_maj = (df_results['lr_accuracy'] > df_results['majority_acc']).sum()
        beats_rnd = (df_results['lr_accuracy'] > df_results['random_acc']).sum()
        print(f"\n  LR beats momentum: {beats_mom}/6 periods")
        print(f"  LR beats majority: {beats_maj}/6 periods")
        print(f"  LR beats random: {beats_rnd}/6 periods")

        # Save results
        results_dict = {
            "experiment_id": "EXP-087",
            "model": "LogisticRegression",
            "target": "3-day EURUSD direction",
            "features": list(features.columns),
            "walk_forward": results,
            "summary": {
                "lr_mean_acc": float(df_results['lr_accuracy'].mean()),
                "lr_mean_auc": float(df_results['lr_auc'].mean()),
                "mom_mean_acc": float(df_results['momentum_acc'].mean()),
                "beats_momentum": int(beats_mom),
                "beats_majority": int(beats_maj),
                "beats_random": int(beats_rnd),
            }
        }
        Path("models/exp087_lr_direction.json").write_text(json.dumps(results_dict, indent=2))
        print(f"\n  Results saved to models/exp087_lr_direction.json")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
