# app/models/basic_model.py
"""Fallback model for Flux.

Returns HOLD only. Never generates random signals.
If no production model is available, we do NOT trade.
"""
import pandas as pd


class BasicModel:
    """Deterministic fallback that always returns HOLD.

    A missing or failed model must never fabricate a trade.
    """

    def __init__(self, model_path=None):
        self.model_path = model_path

    def predict(self, df: pd.DataFrame, news=0.0):
        """Always returns HOLD with zero confidence."""
        return {
            "signal": "HOLD",
            "confidence": 0.0,
            "predicted_change": 0.0,
        }
