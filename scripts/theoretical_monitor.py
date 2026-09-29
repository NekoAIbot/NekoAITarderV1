#!/usr/bin/env python3
"""Flux Theoretical Signal Monitor — tracks active signals against real prices."""
import sys
from pathlib import Path
from typing import Dict, Any, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.market_data_rt import load_market_data
from scripts.signal_lifecycle import get_active_signals, record_tp_hit, close_signal
from scripts.notification_throttle import can_notify, record_notification


def monitor_signal(signal: dict) -> dict:
    """
    Monitor a single active signal against current market data.
    
    Returns dict with update info.
    """
    symbol = signal["symbol"]
    direction = signal["direction"]
    entry = signal["entry"]
    sl = signal.get("stop_loss", signal.get("sl"))
    
    # Get TP levels from various possible field names
    tp_levels = signal.get("tp_levels", [])
    if not tp_levels:
        # Build from take_profit_1, take_profit_2, etc.
        for i in range(1, 6):
            tp = signal.get(f"take_profit_{i}")
            if tp:
                tp_levels.append(tp)
    
    r_value = signal.get("r_value", signal.get("risk_reward", 0))
    
    df = load_market_data(symbol, lookback=5)
    if df is None or len(df) == 0:
        return {"status": "DATA_INTERRUPTED"}
    
    current = float(df["close"].iloc[-1])
    high = float(df["high"].iloc[-1])
    low = float(df["low"].iloc[-1])
    
    result = {"status": "ACTIVE", "current_price": current}
    
    # Check SL
    if direction == "LONG" and low <= sl:
        r = (sl - entry) / r_value if r_value > 0 else -1.0
        close_signal(signal["signal_id"], "SL", r)
        result["status"] = "SL_HIT"
        result["theoretical_r"] = r
        return result
    
    if direction == "SHORT" and high >= sl:
        r = (entry - sl) / r_value if r_value > 0 else -1.0
        close_signal(signal["signal_id"], "SL", r)
        result["status"] = "SL_HIT"
        result["theoretical_r"] = r
        return result
    
    # Check TPs
    for i, tp in enumerate(tp_levels):
        tp_level = i + 1
        already_hit = any(h["tp_level"] == tp_level for h in signal.get("tp_hits", []))
        if already_hit:
            continue
        
        if direction == "LONG" and high >= tp:
            r = (tp - entry) / r_value if r_value > 0 else 0.5
            record_tp_hit(signal["signal_id"], tp_level, tp, r)
            result["status"] = f"TP{tp_level}_HIT"
            result["theoretical_r"] = r
            return result
        
        if direction == "SHORT" and low <= tp:
            r = (entry - tp) / r_value if r_value > 0 else 0.5
            record_tp_hit(signal["signal_id"], tp_level, tp, r)
            result["status"] = f"TP{tp_level}_HIT"
            result["theoretical_r"] = r
            return result
    
    # Calculate theoretical P/L
    if direction == "LONG":
        theoretical_pnl = current - entry
    else:
        theoretical_pnl = entry - current
    
    theoretical_r = theoretical_pnl / r_value if r_value > 0 else 0
    result["theoretical_pnl"] = theoretical_pnl
    result["theoretical_r"] = theoretical_r
    
    return result


def monitor_all_active() -> List[dict]:
    """Monitor all active signals."""
    active = get_active_signals()
    results = []
    for signal in active:
        result = monitor_signal(signal)
        result["signal_id"] = signal["signal_id"]
        results.append(result)
    return results


def main():
    print("Flux Theoretical Signal Monitor")
    results = monitor_all_active()
    print(f"Monitoring {len(results)} active signals")
    for r in results:
        print(f"  {r['signal_id']}: {r['status']}")


if __name__ == "__main__":
    main()
