#!/usr/bin/env python3
"""EXP-088: Random Forest barrier outcome prediction — P(+1R before -1R).

Tests whether RF can predict barrier outcome using features from
prior research (displacement, volatility, trend, cross-pair).

Target: probability that price reaches +1R before -1R over 3 days
where R = ATR(14) at signal time.

Target encoding:
  1 = price reaches +1R before -1R
  0 = price reaches -1R before +1R

Pre-declared parameters (NOT optimized):
  Model: RandomForestClassifier(n_estimators=100, max_depth=6)
  Features: from prior research
  Validation: walk-forward (6 periods)

This replaces the direction target with an economically meaningful
trade outcome target.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

def load_fx_daily(symbol, start="2019-01-01", end="2024-12-31"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    return df[(df.index >= start) & (df.index <= end)].dropna()

def build_features_with_barrier_target(df_eurusd, df_usdjpy=None):
    """Build features and barrier outcome target."""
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

    # Features
    sma20 = close.rolling(20).mean()
    disp = (close - sma20) / atr
    vol = close.pct_change().rolling(60).std()
    vol_pct = vol.rolling(120).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])
    sma50 = close.rolling(50).mean()
    trend = (close > sma50).astype(float)
    ret1 = close.pct_change(1)
    ret5 = close.pct_change(5)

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

    # Barrier outcome target: does price reach +1R before -1R?
    # R = ATR(14) at signal time
    atr_shifted = atr.shift(1)  # Use previous bar's ATR (no leakage)
    target = np.full(len(df_eurusd), np.nan)

    for i in range(len(df_eurusd) - 5):
        r = atr_shifted.iloc[i]
        if np.isnan(r) or r <= 0:
            continue
        # Look forward 3 days to see which barrier is hit first
        tp_price = close.iloc[i] + r
        sl_price = close.iloc[i] - r
        for j in range(i, min(i + 3, len(df_eurusd))):
            if high.iloc[j] >= tp_price:
                target[i] = 1  # +1R hit first
                break
            elif low.iloc[j] <= sl_price:
                target[i] = 0  # -1R hit first
                break
        # If neither hit in 3 days, mark as 0 (conservative)

    target = pd.Series(target, index=df_eurusd.index, name="barrier_outcome")
    return features, target

def run_walk_forward(X, y, n_periods=6, min_train=200):
    """Walk-forward validation with Random Forest."""
    n = len(X)
    valid_mask = y.notna()
    X_valid = X[valid_mask]
    y_valid = y[valid_mask]

    n_valid = len(X_valid)
    period_size = (n_valid - min_train) // n_periods

    results = []
    for p in range(n_periods):
        train_end = min_train + p * period_size
        test_start = train_end
        test_end = min(test_start + period_size, n_valid)

        if test_end <= test_start:
            continue

        X_tr = X_valid.iloc[:train_end]
        y_tr = y_valid.iloc[:train_end]
        X_te = X_valid.iloc[test_start:test_end]
        y_te = y_valid.iloc[test_start:test_end]

        if len(X_tr) < 50 or len(X_te) < 15:
            continue

        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=2,
        )
        rf.fit(X_tr.values, y_tr.values)

        y_pred = rf.predict(X_te.values)
        y_prob = rf.predict_proba(X_te.values)[:, 1]

        # Baseline: always predict majority class (up)
        maj_pred = np.ones(len(y_te))
        # Baseline: previous-bar direction (momentum)
        mom_pred = (X_te["ret1"] > 0).astype(int).values
        # Baseline: random
        rand_pred = np.random.RandomState(42 + p).randint(0, 2, len(y_te))

        try:
            auc = roc_auc_score(y_te, y_prob)
        except ValueError:
            auc = 0.5

        results.append({
            "period": p + 1,
            "train_size": len(X_tr),
            "test_size": len(X_te),
            "rf_accuracy": accuracy_score(y_te, y_pred),
            "rf_logloss": log_loss(y_te, y_prob),
            "rf_auc": auc,
            "maj_accuracy": accuracy_score(y_te, maj_pred),
            "mom_accuracy": accuracy_score(y_te, mom_pred),
            "rand_accuracy": accuracy_score(y_te, rand_pred),
        })

    return results

def main():
    print("=" * 70)
    print("EXP-088: Random Forest Barrier Outcome Prediction")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    usdjpy = load_fx_daily("USDJPY")

    X, y = build_features_with_barrier_target(eurusd, usdjpy)
    print(f"\nFeatures: {X.shape}")
    print(f"Target distribution: {y.value_counts().to_dict()}")

    results = run_walk_forward(X, y, n_periods=6)
    if results:
        df = pd.DataFrame(results)
        print(f"\n{'Period':>8} | {'RF Acc':>8} | {'RF AUC':>8} | {'Mom Acc':>8} | {'Maj Acc':>8}")
        print(f"{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}")
        for _, r in df.iterrows():
            print(f"{int(r['period']):>8} | {r['rf_accuracy']:>8.4f} | {r['rf_auc']:>8.4f} | {r['mom_accuracy']:>8.4f} | {r['maj_accuracy']:>8.4f}")

        print(f"\nSummary:")
        print(f"  RF mean accuracy: {df['rf_accuracy'].mean():.4f}")
        print(f"  RF mean AUC: {df['rf_auc'].mean():.4f}")
        beats_mom = (df['rf_accuracy'] > df['mom_accuracy']).sum()
        beats_maj = (df['rf_accuracy'] > df['maj_accuracy']).sum()
        print(f"  RF beats momentum: {beats_mom}/6")
        print(f"  RF beats majority: {beats_maj}/6")

        Path("models/exp088_rf_barrier.json").write_text(json.dumps({
            "experiment_id": "EXP-088",
            "model": "RandomForestClassifier",
            "target": "P(+1R before -1R) over 3 days",
            "summary": {
                "rf_mean_acc": float(df['rf_accuracy'].mean()),
                "rf_mean_auc": float(df['rf_auc'].mean()),
                "beats_momentum": int(beats_mom),
                "beats_majority": int(beats_maj),
            },
            "walk_forward": results,
        }, indent=2))
        print(f"\n  Results saved.")

    print("\nDONE")

if __name__ == "__main__":
    main()
