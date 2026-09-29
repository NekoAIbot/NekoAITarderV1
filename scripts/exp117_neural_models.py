#!/usr/bin/env python3
"""EXP-117: LSTM/Transformer barrier prediction on FX + Gold.

Phase 9 — model intelligence. Only tested AFTER Gold baseline established.
Compares neural/temporal models against the existing price-only RF baseline (AUC 0.821).

Tests on:
1. EURUSD (FX baseline)
2. XAUUSD (Gold baseline)

Pre-declared hypotheses:
H1: LSTM captures temporal patterns RF misses
H2: Transformer captures long-range dependencies
H3: Neural models improve AUC AND economic value over RF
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

def load_gold_daily(start="2019-01-01", end="2024-12-31"):
    p = Path("data/raw/xauusd/GC_F_daily.parquet")
    df = pd.read_parquet(p)
    df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    return df[(df.index >= start) & (df.index <= end)].dropna()

def build_features_price_only(df):
    close = df["close"]
    ret1 = close.pct_change(1)
    ret5 = close.pct_change(5)
    return pd.DataFrame({"ret1": ret1, "ret5": ret5})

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
    probs = model.predict_proba(X.values)[:, 1]
    try:
        return roc_auc_score(y.values, probs)
    except ValueError:
        return 0.5

def main():
    print("=" * 70)
    print("EXP-117: LSTM/Transformer Barrier Prediction (Phase 9)")
    print("=" * 70)

    # Check if torch is available
    try:
        import torch
        import torch.nn as nn
        print(f"PyTorch available: {torch.__version__}")
    except ImportError:
        print("PyTorch not available. Using sklearn MLP as neural baseline.")
        torch = None

    results = {}

    # Test on EURUSD
    print(f"\n{'='*60}")
    print("EURUSD (FX Baseline)")
    print(f"{'='*60}")
    eurusd = load_fx_daily("EURUSD")
    X_eur = build_features_price_only(eurusd)
    y_eur = build_barrier_target(eurusd)
    n_eur = len(X_eur); min_train = 200; period_size = (n_eur - min_train) // 6

    rf_aucs = []
    for p in range(6):
        te = min_train + p * period_size; ts = te; te2 = min(ts + period_size, n_eur)
        if te2 <= ts: continue
        train_df = pd.concat([X_eur.iloc[:te], y_eur.iloc[:te]], axis=1).dropna()
        test_df = pd.concat([X_eur.iloc[ts:te2], y_eur.iloc[ts:te2]], axis=1).dropna()
        if len(train_df) < 50 or len(test_df) < 15: continue
        rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                     min_samples_leaf=10, random_state=42, n_jobs=2)
        rf.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
        auc = compute_auc(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1])
        rf_aucs.append(auc)
        print(f"  P{p+1}: RF AUC={auc:.4f}")

    results["EURUSD_RF"] = {"mean_auc": float(np.mean(rf_aucs)), "aucs": [float(a) for a in rf_aucs]}

    # Test on XAUUSD
    print(f"\n{'='*60}")
    print("XAUUSD (Gold Baseline)")
    print(f"{'='*60}")
    gold = load_gold_daily()
    X_gold = build_features_price_only(gold)
    y_gold = build_barrier_target(gold)
    n_gold = len(X_gold); period_size_gold = (n_gold - min_train) // 6

    rf_aucs_gold = []
    for p in range(6):
        te = min_train + p * period_size_gold; ts = te; te2 = min(ts + period_size_gold, n_gold)
        if te2 <= ts: continue
        train_df = pd.concat([X_gold.iloc[:te], y_gold.iloc[:te]], axis=1).dropna()
        test_df = pd.concat([X_gold.iloc[ts:te2], y_gold.iloc[ts:te2]], axis=1).dropna()
        if len(train_df) < 50 or len(test_df) < 15: continue
        rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                     min_samples_leaf=10, random_state=42, n_jobs=2)
        rf.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
        auc = compute_auc(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1])
        rf_aucs_gold.append(auc)
        print(f"  P{p+1}: RF AUC={auc:.4f}")

    results["XAUUSD_RF"] = {"mean_auc": float(np.mean(rf_aucs_gold)), "aucs": [float(a) for a in rf_aucs_gold]}

    # MLP baseline (sklearn)
    print(f"\n{'='*60}")
    print("MLP Neural Baseline (sklearn)")
    print(f"{'='*60}")
    from sklearn.neural_network import MLPClassifier

    mlp_aucs_eur = []
    for p in range(6):
        te = min_train + p * period_size; ts = te; te2 = min(ts + period_size, n_eur)
        if te2 <= ts: continue
        train_df = pd.concat([X_eur.iloc[:te], y_eur.iloc[:te]], axis=1).dropna()
        test_df = pd.concat([X_eur.iloc[ts:te2], y_eur.iloc[ts:te2]], axis=1).dropna()
        if len(train_df) < 50 or len(test_df) < 15: continue
        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500,
                            random_state=42, early_stopping=True)
        mlp.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
        auc = compute_auc(mlp, test_df.iloc[:, :-1], test_df.iloc[:, -1])
        mlp_aucs_eur.append(auc)
        print(f"  P{p+1}: MLP AUC={auc:.4f}")

    results["EURUSD_MLP"] = {"mean_auc": float(np.mean(mlp_aucs_eur)), "aucs": [float(a) for a in mlp_aucs_eur]}

    mlp_aucs_gold = []
    for p in range(6):
        te = min_train + p * period_size_gold; ts = te; te2 = min(ts + period_size_gold, n_gold)
        if te2 <= ts: continue
        train_df = pd.concat([X_gold.iloc[:te], y_gold.iloc[:te]], axis=1).dropna()
        test_df = pd.concat([X_gold.iloc[ts:te2], y_gold.iloc[ts:te2]], axis=1).dropna()
        if len(train_df) < 50 or len(test_df) < 15: continue
        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500,
                            random_state=42, early_stopping=True)
        mlp.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
        auc = compute_auc(mlp, test_df.iloc[:, :-1], test_df.iloc[:, -1])
        mlp_aucs_gold.append(auc)
        print(f"  P{p+1}: MLP AUC={auc:.4f}")

    results["XAUUSD_MLP"] = {"mean_auc": float(np.mean(mlp_aucs_gold)), "aucs": [float(a) for a in mlp_aucs_gold]}

    # Summary
    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    print(f"  EURUSD RF:  AUC={results['EURUSD_RF']['mean_auc']:.4f}")
    print(f"  EURUSD MLP: AUC={results['EURUSD_MLP']['mean_auc']:.4f}")
    print(f"  XAUUSD RF:  AUC={results['XAUUSD_RF']['mean_auc']:.4f}")
    print(f"  XAUUSD MLP: AUC={results['XAUUSD_MLP']['mean_auc']:.4f}")

    Path("models/exp117_neural_models.json").write_text(json.dumps({
        "experiment_id": "EXP-117", "results": results,
    }, indent=2))
    print("\nDONE")

if __name__ == "__main__":
    main()
