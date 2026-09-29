#!/usr/bin/env python3
"""Train and save the frozen model artifact for Flux RF Barrier v1.0."""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json
import joblib
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.ensemble import RandomForestClassifier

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

def train_symbol(df, symbol):
    """Train RF model for a single symbol."""
    X = build_features_price_only(df)
    y = build_barrier_target(df)
    train_df = pd.concat([X, y], axis=1).dropna()
    
    if len(train_df) < 50:
        print(f"  {symbol}: insufficient data ({len(train_df)} rows)")
        return None
    
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=6, min_samples_leaf=10,
        random_state=42, n_jobs=2
    )
    rf.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
    print(f"  {symbol}: trained on {len(train_df)} samples")
    return rf

def main():
    print("=" * 60)
    print("Training Frozen Model Artifact — Flux RF Barrier v1.0")
    print("=" * 60)
    
    models = {}
    
    # Train FX models
    for sym in ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF"]:
        df = load_fx_daily(sym)
        m = train_symbol(df, sym)
        if m: models[sym] = m
    
    # Train Gold model
    df_gold = load_gold_daily()
    m_gold = train_symbol(df_gold, "XAUUSD")
    if m_gold: models["XAUUSD"] = m_gold
    
    # Save model artifact
    artifact = {
        "model_version": "FLUX-RF-BARRIER-v1.0",
        "frozen_at": "2026-09-20",
        "models": models,
        "config": {
            "features": ["ret1", "ret5"],
            "target": "barrier_outcome",
            "tp_mult": 0.5,
            "sl_mult": 1.0,
            "hold_bars": 3,
            "trend_filter": "close > SMA50",
            "prob_threshold": 0.55,
        }
    }
    
    output_path = Path("models/flux_rf_barrier_v1.0.joblib")
    joblib.dump(artifact, output_path)
    print(f"\nModel artifact saved: {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024:.1f} KB")
    print(f"Models: {list(models.keys())}")
    
    # Verify by loading
    loaded = joblib.load(output_path)
    print(f"Verification: loaded {len(loaded['models'])} models")
    
    # Test prediction
    test_X = np.array([[0.001, 0.005]])
    for sym, model in loaded['models'].items():
        prob = model.predict_proba(test_X)[0][1]
        print(f"  {sym}: test prediction P(+0.5R)={prob:.4f}")
    
    print("\nDONE")

if __name__ == "__main__":
    main()
