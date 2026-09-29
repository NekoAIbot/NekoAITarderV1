#!/usr/bin/env python3
"""Flux Production Signal Pipeline — Phase 7.

Outputs structured signals with all required fields.
Includes risk checks and rejection reasons.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json
from datetime import datetime
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.ensemble import RandomForestClassifier
import joblib

# Deriv specifications
DERIV_SPECS = {
    "EURUSD": {"contract_size": 100000, "min_size": 0.01, "pip_size": 0.0001, "pip_value_per_lot": 10.0, "margin_rate": 0.001, "min_spread_pips": 0.44},
    "GBPUSD": {"contract_size": 100000, "min_size": 0.01, "pip_size": 0.0001, "pip_value_per_lot": 10.0, "margin_rate": 0.001, "min_spread_pips": 1.4},
    "AUDUSD": {"contract_size": 100000, "min_size": 0.01, "pip_size": 0.0001, "pip_value_per_lot": 10.0, "margin_rate": 0.001, "min_spread_pips": 0.16},
    "USDCHF": {"contract_size": 100000, "min_size": 0.01, "pip_size": 0.0001, "pip_value_per_lot": 10.0, "margin_rate": 0.001, "min_spread_pips": 0.5},
    "XAUUSD": {"contract_size": 100, "min_size": 0.01, "point_size": 0.01, "point_value_per_lot": 1.0, "margin_rate": 0.0013, "min_spread_points": 0.16},
}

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

def generate_signal(df, model, symbol, account_equity, prob_threshold=0.55, risk_percent=0.01):
    """Generate a single signal with full risk checks."""
    spec = DERIV_SPECS[symbol]
    X = build_features_price_only(df)
    close = df["close"]
    high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    sma50 = close.rolling(50).mean()
    
    # Get latest valid bar
    i = len(X) - 1
    while i >= 0 and (np.isnan(X.iloc[i, 0]) or np.isnan(X.iloc[i, 1]) or np.isnan(atr.iloc[i])):
        i -= 1
    
    if i < 0:
        return {"status": "REJECTED", "reason": "No valid data"}
    
    # Model prediction
    x_row = X.iloc[i].values.reshape(1, -1)
    prob = model.predict_proba(x_row)[0][1]
    
    # Trend filter
    trend_pass = close.iloc[i] > sma50.iloc[i]
    
    # ATR and prices
    current_atr = atr.iloc[i]
    entry_price = close.iloc[i + 1] if i + 1 < len(close) else close.iloc[i]
    
    # Barriers
    tp = entry_price + current_atr * 0.5
    sl = entry_price - current_atr * 1.0
    
    # Position sizing
    if "pip_value_per_lot" in spec:
        atr_pips = current_atr / spec["pip_size"]
        risk_per_lot = atr_pips * spec["pip_value_per_lot"]
    else:
        atr_points = current_atr / spec["point_size"]
        risk_per_lot = atr_points * spec["point_value_per_lot"]
    
    max_risk_amount = account_equity * risk_percent
    lots = max_risk_amount / risk_per_lot if risk_per_lot > 0 else 0
    lots = max(lots, spec["min_size"])
    lots = round(lots, 2)
    
    # Margin check
    notional = lots * spec["contract_size"] * entry_price
    margin = notional * spec["margin_rate"]
    
    # Spread cost
    if "pip_value_per_lot" in spec:
        spread_cost = spec["min_spread_pips"] * spec["pip_value_per_lot"] * lots
    else:
        spread_cost = spec["min_spread_points"] * spec["point_value_per_lot"] * lots
    
    # Risk checks
    if prob < prob_threshold:
        return {
            "status": "REJECTED",
            "reason": f"Probability {prob:.3f} below threshold {prob_threshold}",
            "symbol": symbol,
            "model_probability": float(prob),
        }
    
    if not trend_pass:
        return {
            "status": "REJECTED",
            "reason": "Trend filter failed (price < SMA50)",
            "symbol": symbol,
            "model_probability": float(prob),
            "trend_state": "BELOW_SMA50",
        }
    
    if account_equity < margin + spread_cost + risk_per_lot * lots:
        return {
            "status": "REJECTED",
            "reason": f"Account too small for required risk constraint",
            "symbol": symbol,
            "model_probability": float(prob),
            "account_equity": account_equity,
            "required_margin": round(margin, 2),
            "required_risk": round(risk_per_lot * lots, 2),
        }
    
    # Signal accepted
    return {
        "status": "PAPER_TRADE",
        "timestamp": str(df.index[i + 1]) if i + 1 < len(df.index) else str(df.index[i]),
        "symbol": symbol,
        "direction": "LONG" if prob >= 0.5 else "SHORT",
        "model_probability": float(prob),
        "model_version": "FLUX-RF-BARRIER-v1.0",
        "feature_version": "price_only_ret1_ret5",
        "trend_state": "ABOVE_SMA50" if trend_pass else "BELOW_SMA50",
        "entry_reference": float(entry_price),
        "stop_loss": float(sl),
        "take_profit": float(tp),
        "r_definition": "ATR(14)",
        "expected_reward": float(current_atr * 0.5),
        "expected_risk": float(current_atr * 1.0),
        "spread": float(spread_cost),
        "estimated_execution_cost": float(spread_cost),
        "confidence": float(prob),
        "calibration_ratio": 0.986,
        "reason_for_qualification": "All checks passed",
        "position_size_lots": lots,
        "margin_required": round(margin, 2),
        "risk_amount": round(risk_per_lot * lots, 2),
    }

def main():
    print("=" * 70)
    print("Flux Production Signal Pipeline — Phase 7")
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # Load frozen model
    artifact = joblib.load("models/flux_rf_barrier_v1.0.joblib")
    models = artifact["models"]
    
    # Test with different account sizes
    test_accounts = [5, 10, 20, 50, 100, 500, 1000]
    
    all_signals = []
    
    for account in test_accounts:
        print(f"\n--- Account: ${account} ---")
        for symbol, model in models.items():
            if symbol == "EURUSD":
                df = load_fx_daily(symbol)
            elif symbol == "XAUUSD":
                df = load_gold_daily()
            else:
                df = load_fx_daily(symbol)
            
            signal = generate_signal(df, model, symbol, account)
            all_signals.append(signal)
            
            if signal["status"] == "PAPER_TRADE":
                print(f"  {symbol}: {signal['status']} — {signal['direction']} @ {signal['entry_reference']:.2f} (P={signal['model_probability']:.3f})")
            else:
                print(f"  {symbol}: {signal['status']} — {signal.get('reason', 'N/A')}")
    
    # Save signals
    Path("models/production_signals.json").write_text(json.dumps({
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_version": "FLUX-RF-BARRIER-v1.0",
        "signals": all_signals,
    }, indent=2))
    print(f"\nSignals saved to models/production_signals.json")
    print("\nDONE")

if __name__ == "__main__":
    main()
