#!/usr/bin/env python3
"""EXP-099: Feature importance analysis for RF barrier model.

Uses permutation importance and ablation testing to determine
which features the model actually uses. No parameter optimization.

Pre-declared feature groups for ablation:
- price/return: ret1, ret5
- volatility: vol_pct
- trend: trend
- cross-pair: cross_disp
- dislocation: atr_disp

For each group:
1. Train model with all features
2. Compute OOS AUC
3. Remove feature group
4. Recompute OOS AUC
5. Compare

This identifies which information the model actually uses.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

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

def build_barrier_target(df, tp_mult=0.5, sl_mult=1.0, hold_bars=3):
    close = df["close"]; high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().shift(1)
    target = np.full(len(df), np.nan)
    for i in range(len(df) - hold_bars):
        r = atr.iloc[i]
        if np.isnan(r) or r <= 0: continue
        tp = close.iloc[i] + r * tp_mult; sl = close.iloc[i] - r * sl_mult
        for j in range(i, min(i + hold_bars, len(df))):
            if high.iloc[j] >= tp: target[i] = 1; break
            elif low.iloc[j] <= sl: target[i] = 0; break
    return pd.Series(target, index=df.index)

def compute_auc(model, X, y):
    """Compute OOS AUC."""
    probs = model.predict_proba(X.values)[:, 1]
    try:
        return roc_auc_score(y.values, probs)
    except ValueError:
        return 0.5

def main():
    print("=" * 70)
    print("EXP-099: Feature Importance and Ablation Analysis")
    print("=" * 70)
    eurusd = load_fx_daily("EURUSD"); usdjpy = load_fx_daily("USDJPY")
    X = build_features(eurusd, usdjpy)
    y = build_barrier_target(eurusd, tp_mult=0.5, sl_mult=1.0)
    n = len(X); min_train = 200; period_size = (n - min_train) // 6

    # Feature groups for ablation
    groups = {
        "all": list(X.columns),
        "no_price": ["vol_pct", "trend", "cross_disp", "atr_disp"],
        "no_volatility": ["ret1", "ret5", "trend", "cross_disp", "atr_disp"],
        "no_trend": ["ret1", "ret5", "vol_pct", "cross_disp", "atr_disp"],
        "no_crosspair": ["ret1", "ret5", "vol_pct", "trend", "atr_disp"],
        "no_disp": ["ret1", "ret5", "vol_pct", "trend", "cross_disp"],
    }

    results = {}
    for group_name, features in groups.items():
        aucs = []
        for p in range(6):
            te = min_train + p * period_size; ts = te; te2 = min(ts + period_size, n)
            if te2 <= ts: continue
            train_df = pd.concat([X.iloc[:te][features], y.iloc[:te]], axis=1).dropna()
            test_df = pd.concat([X.iloc[ts:te2][features], y.iloc[ts:te2]], axis=1).dropna()
            if len(train_df) < 50 or len(test_df) < 15: continue
            rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                         min_samples_leaf=10, random_state=42, n_jobs=2)
            rf.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
            auc = compute_auc(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1])
            aucs.append(auc)
        if aucs:
            results[group_name] = {"features": features, "mean_auc": float(np.mean(aucs)),
                                   "aucs": [float(a) for a in aucs]}

    print(f"\n{'Group':>15} | {'Mean AUC':>10} | {'Delta vs All':>12}")
    print("-" * 45)
    baseline = results.get("all", {}).get("mean_auc", 0)
    for name, r in results.items():
        delta = r["mean_auc"] - baseline
        print(f"{name:>15} | {r['mean_auc']:>10.4f} | {delta:>+12.4f}")

    # Identify most important feature group
    print(f"\nFeature importance ranking (by AUC drop when removed):")
    drops = [(name, baseline - r["mean_auc"]) for name, r in results.items() if name != "all"]
    drops.sort(key=lambda x: x[1], reverse=True)
    for name, drop in drops:
        print(f"  {name:>15}: AUC drop = {drop:+.4f}")

    Path("models/exp099_feature_importance.json").write_text(json.dumps({
        "experiment_id": "EXP-099",
        "ablation_results": results,
        "ranking": [{"group": name, "auc_drop": float(drop)} for name, drop in drops],
    }, indent=2))
    print("\nResults saved.")
    print("\nDONE")

if __name__ == "__main__":
    main()
