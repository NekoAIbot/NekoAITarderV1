#!/usr/bin/env python3
"""Flux Multi-TP Generator — derives TP levels from real market structure."""
import numpy as np
import pandas as pd
from typing import List, Optional, Dict, Any


def find_swing_highs(df: pd.DataFrame, window: int = 5) -> List[float]:
    """Find swing high prices."""
    highs = df["high"].values
    swing_highs = []
    for i in range(window, len(highs) - window):
        if highs[i] == max(highs[i - window:i + window + 1]):
            swing_highs.append(highs[i])
    return swing_highs


def find_swing_lows(df: pd.DataFrame, window: int = 5) -> List[float]:
    """Find swing low prices."""
    lows = df["low"].values
    swing_lows = []
    for i in range(window, len(lows) - window):
        if lows[i] == min(lows[i - window:i + window + 1]):
            swing_lows.append(lows[i])
    return swing_lows


def calculate_atr(df: pd.DataFrame, period: int = 14) -> float:
    """Calculate ATR."""
    high = df["high"]
    low = df["low"]
    close = df["close"]
    tr = pd.concat([
        high - low,
        abs(high - close.shift(1)),
        abs(low - close.shift(1))
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean().iloc[-1]


def generate_tp_levels(
    df: pd.DataFrame,
    direction: str,
    entry: float,
    sl: float,
    atr: float,
    max_tps: int = 5,
) -> Dict[str, Any]:
    """
    Generate TP levels from real market structure.
    
    Returns dict with TP levels and reasoning.
    """
    swing_highs = find_swing_highs(df)
    swing_lows = find_swing_lows(df)
    
    if direction == "LONG":
        # TPs above entry
        candidates = [h for h in swing_highs if h > entry]
        candidates.sort()
    else:
        # TPs below entry
        candidates = [l for l in swing_lows if l < entry]
        candidates.sort(reverse=True)
    
    # Add ATR-based targets
    if direction == "LONG":
        atr_targets = [
            entry + atr * 0.5,
            entry + atr * 1.0,
            entry + atr * 1.5,
            entry + atr * 2.0,
            entry + atr * 3.0,
        ]
    else:
        atr_targets = [
            entry - atr * 0.5,
            entry - atr * 1.0,
            entry - atr * 1.5,
            entry - atr * 2.0,
            entry - atr * 3.0,
        ]
    
    # Merge and deduplicate
    all_candidates = candidates + atr_targets
    if direction == "LONG":
        all_candidates = sorted(set([c for c in all_candidates if c > entry]))
    else:
        all_candidates = sorted(set([c for c in all_candidates if c < entry]), reverse=True)
    
    # Take up to max_tps
    tps = all_candidates[:max_tps]
    
    # Generate reasoning
    reasoning = []
    for i, tp in enumerate(tps):
        if i < len(candidates):
            reasoning.append(f"TP{i+1} — swing {'high' if direction == 'LONG' else 'low'}")
        else:
            reasoning.append(f"TP{i+1} — ATR extension")
    
    return {
        "tp_levels": tps,
        "reasoning": reasoning,
        "count": len(tps),
    }
