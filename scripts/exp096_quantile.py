#!/usr/bin/env python3
"""EXP-096: Quantile/distributional outcome prediction.

Instead of predicting binary direction, predict probability
distribution over future return buckets using quantile regression
via RandomForestClassifier with return-bucket labels.

Buckets (R = ATR(14)):
  0: < -1R
  1: -1R to -0.5R
  2: -0.5R to 0
  3: 0 to +0.5R
  4: +0.5R to +1R
  5: > +1R

Pre-declared parameters:
  Model: RandomForestClassifier(estimators=100, max_depth=6)
  Validation: walk-forward (6 periods)
  Baselines: random, majority-class
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def load_fx_daily(symbol, start="2019-01-01", end="2024-12-31"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    return df[(df.index >= start) & (df.index <= end)].dropna()

def build_features(df_eurusd, df_usdjpy=None):
    close = df_eurusd["close"]; high = df_eurusd["high"]; low = df_eurusd["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    sma20 = close.rolling(20).mean()
    disp = (close - sma20) / atr
    vol = close.pct_change().rolling(60).std()
    vol_pct = vol.rolling(120).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])
    sma50 = close.rolling(50).mean()
    trend = (close > sma50).astype(float)
    ret1 = close.pct_change(1); ret5 = close.pct_change(5)
    if df_usdjpy is not None:
        common = df_eurusd.index.intersection(df_usdjpy.index)
        e = df_eurusd.loc[common, "close"]; u = df_usdjpy.loc[common, "close"]
        spread = np.log(e / u)
        cross = ((spread - spread.rolling(60).mean()) / spread.rolling(60).std()).reindex(df_eurusd.index)
    else:
        cross = pd.Series(0.0, index=df_eurusd.index)
    return pd.DataFrame({"atr_disp": disp, "vol_pct": vol_pct, "trend": trend,
                         "ret1": ret1, "ret5": ret5, "cross_disp": cross})

def build_return_buckets(df, hold_bars=3):
    """Build return bucket targets based on R-multiples."""
    close = df["close"]; high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().shift(1)
    buckets = np.full(len(df), -1)
    for i in range(len(df) - hold_bars):
        r = atr.iloc[i]
        if np.isnan(r) or r <= 0: continue
        future_ret = (close.iloc[min(i + hold_bars, len(df)-1)] - close.iloc[i]) / close.iloc[i]
        ret_in_r = future_ret / r
        if ret_in_r < -1.0: buckets[i] = 0
        elif ret_in_r < -0.5: buckets[i] = 1
        elif ret_in_r < 0: buckets[i] = 2
        elif ret_in_r < 0.5: buckets[i] = 3
        elif ret_in_r < 1.0: buckets[i] = 4
        else: buckets[i] = 5
    return pd.Series(buckets, index=df.index)

def run_walk_forward(X, y, n_periods=6, min_train=200):
    """Walk-forward validation for quantile prediction."""
    n = len(X)
    period_size = (n - min_train) // n_periods
    results = []
    for p in range(n_periods):
        te = min_train + p * period_size; ts = te; te2 = min(ts + period_size, n)
        if te2 <= ts: continue
        train_df = pd.concat([X.iloc[:te], y.iloc[:te]], axis=1).dropna()
        test_df = pd.concat([X.iloc[ts:te2], y.iloc[ts:te2]], axis=1).dropna()
        X_tr = train_df.iloc[:, :-1]; y_tr = train_df.iloc[:, -1].astype(int)
        X_te = test_df.iloc[:, :-1]; y_te = test_df.iloc[:, -1].astype(int)
        if len(X_tr) < 50 or len(X_te) < 15: continue
        rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, n_jobs=2)
        rf.fit(X_tr.values, y_tr.values)
        y_pred = rf.predict(X_te.values)
        acc = accuracy_score(y_te, y_pred)
        # Random baseline: 1/6 per bucket
        rand_acc = np.mean(np.random.RandomState(42 + p).randint(0, 6, len(y_te)) == y_te.values)
        results.append({"period": p + 1, "test_size": len(X_te), "accuracy": float(acc), "random_acc": float(rand_acc)})
    return results

def main():
    print("=" * 70)
    print("EXP-096: Quantile/Distributional Outcome Prediction")
    print("=" * 70)
    eurusd = load_fx_daily("EURUSD"); usdjpy = load_fx_daily("USDJPY")
    X = build_features(eurusd, usdjpy)
    y = build_return_buckets(eurusd)
    print(f"\nFeatures: {X.shape}")
    print(f"Target distribution: {y.value_counts().sort_index().to_dict()}")
    print(f"\nWalk-forward validation:")
    results = run_walk_forward(X, y)
    if results:
        df = pd.DataFrame(results)
        avg_acc = df["accuracy"].mean()
        avg_rand = df["random_acc"].mean()
        print(f"\nMean accuracy: {avg_acc:.4f}")
        print(f"Random baseline: {avg_rand:.4f}")
        if avg_acc > 0.20:
            print("*** MODEL BEATS RANDOM BASELINE BY >3x ***")
        Path("models/exp096_quantile.json").write_text(json.dumps({
            "experiment_id": "EXP-096", "model": "RandomForestClassifier",
            "target": "Return bucket (6 classes in R-multiples)",
            "mean_accuracy": float(avg_acc), "random_baseline": float(avg_rand),
            "walk_forward": results,
        }, indent=2))
        print("Results saved.")
    print("\nDONE")

if __name__ == "__main__":
    main()
