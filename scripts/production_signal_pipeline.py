#!/usr/bin/env python3
"""Flux Production Signal Pipeline.

End-to-end signal generation using the validated RF model:
- Price-only features (ret1, ret5)
- +0.5R/-1R asymmetric barrier target
- Trend filter (price > SMA50)
- Probability threshold 0.55
- Walk-forward validated

Generates structured signals for FX + Gold.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json
from datetime import datetime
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

def generate_signals(df, model, trend_filter, prob_threshold=0.55):
    """Generate trading signals for the latest data."""
    X = build_features_price_only(df)
    close = df["close"]
    high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    
    signals = []
    for i in range(len(X) - 5):
        if np.isnan(X.iloc[i, 0]) or np.isnan(X.iloc[i, 1]): continue
        if i >= len(trend_filter) or not trend_filter.iloc[i]: continue
        x_row = X.iloc[i].values.reshape(1, -1)
        if np.any(np.isnan(x_row)): continue
        pp = model.predict_proba(x_row)[0][1]
        if pp < prob_threshold: continue
        direction = 1 if pp >= 0.5 else -1
        ep = close.iloc[i + 1]
        ea = atr.iloc[i + 1]
        if np.isnan(ea) or ea <= 0: continue
        tp = ep + ea * 0.5
        sl = ep - ea * 1.0
        signals.append({
            "date": str(df.index[i + 1]),
            "direction": "LONG" if direction == 1 else "SHORT",
            "entry_price": float(ep),
            "take_profit": float(tp),
            "stop_loss": float(sl),
            "probability": float(pp),
            "atr": float(ea),
            "ret1": float(X.iloc[i, 0]),
            "ret5": float(X.iloc[i, 1]),
        })
    return signals

def main():
    print("=" * 70)
    print("FLUX — PRODUCTION SIGNAL PIPELINE")
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    all_signals = {}
    
    # FX symbols
    fx_symbols = ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF"]
    for sym in fx_symbols:
        df = load_fx_daily(sym)
        X = build_features_price_only(df)
        y = build_barrier_target(df)
        n = len(X); min_train = 200; period_size = (n - min_train) // 6
        
        # Train on all data
        train_df = pd.concat([X, y], axis=1).dropna()
        rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                     min_samples_leaf=10, random_state=42, n_jobs=2)
        rf.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
        
        # Trend filter
        close = df["close"]; sma50 = close.rolling(50).mean()
        trend_filter = (close > sma50).fillna(False)
        
        # Generate signals for last 30 days
        recent_signals = generate_signals(df.iloc[-30:], rf, trend_filter.iloc[-30:])
        all_signals[sym] = recent_signals
        print(f"\n{sym}: {len(recent_signals)} signals in last 30 days")
        for s in recent_signals[-3:]:
            print(f"  {s['date']}: {s['direction']} @ {s['entry_price']:.2f} (P={s['probability']:.3f})")
    
    # Gold
    df_gold = load_gold_daily()
    X_gold = build_features_price_only(df_gold)
    y_gold = build_barrier_target(df_gold)
    train_df_gold = pd.concat([X_gold, y_gold], axis=1).dropna()
    rf_gold = RandomForestClassifier(n_estimators=100, max_depth=6,
                                      min_samples_leaf=10, random_state=42, n_jobs=2)
    rf_gold.fit(train_df_gold.iloc[:, :-1].values, train_df_gold.iloc[:, -1].values.astype(int))
    close_gold = df_gold["close"]; sma50_gold = close_gold.rolling(50).mean()
    trend_filter_gold = (close_gold > sma50_gold).fillna(False)
    gold_signals = generate_signals(df_gold.iloc[-30:], rf_gold, trend_filter_gold.iloc[-30:])
    all_signals["XAUUSD"] = gold_signals
    print(f"\nXAUUSD: {len(gold_signals)} signals in last 30 days")
    for s in gold_signals[-3:]:
        print(f"  {s['date']}: {s['direction']} @ {s['entry_price']:.2f} (P={s['probability']:.3f})")
    
    # Save signals
    Path("models/production_signals.json").write_text(json.dumps({
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "signals": all_signals,
    }, indent=2))
    print(f"\nSignals saved to models/production_signals.json")
    print("\nDONE")

if __name__ == "__main__":
    main()
