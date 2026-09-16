# app/models/momentum_model.py
"""Simple heuristic momentum model for Flux.

This is a deterministic fallback that does NOT require news at import time.
"""
import pandas as pd


class MomentumModel:
    """Simple heuristic: compare last close vs N bars ago."""

    def __init__(self, lookback: int = 5):
        self.lookback = lookback

    def predict(self, data: pd.DataFrame, news=0.0):
        """Predict direction based on recent momentum."""
        if len(data) <= self.lookback:
            return {"signal": "HOLD", "predicted_change": 0.0, "confidence": 0.0}
        close = data["close"]
        past = close.iloc[-(self.lookback + 1)]
        now = close.iloc[-1]
        pct = (now - past) / past * 100
        sig = "BUY" if pct > 0 else "SELL" if pct < 0 else "HOLD"
        conf = min(abs(pct) * 2, 100.0)
        return {"signal": sig, "predicted_change": pct, "confidence": conf}
