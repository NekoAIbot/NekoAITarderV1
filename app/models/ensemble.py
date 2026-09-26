"""Ensemble model that combines predictions from multiple sub-models."""
import numpy as np


class EnsembleModel:
    """Combines RF, XGB, LSTM, CNN predictions via averaging.

    All sub-models must implement predict(df, news) -> dict.
    Uses lazy imports to avoid loading heavy ML libraries at module import time.
    """

    def __init__(self, lookback=20):
        self.lookback = lookback
        self.models = []
        self.model_names = []

        # Lazy-load: only add models that can be instantiated
        try:
            from .rf_model import RFModel
            self.models.append(RFModel())
            self.model_names.append("RF")
        except Exception as e:
            print(f"RFModel unavailable: {e}")

        try:
            from .xgb_model import XGBModel
            self.models.append(XGBModel())
            self.model_names.append("XGB")
        except Exception as e:
            print(f"XGBModel unavailable: {e}")

        # LSTM and CNN require TensorFlow
        try:
            from .lstm_model import LSTMModel
            self.models.append(LSTMModel(lookback=lookback))
            self.model_names.append("LSTM")
        except Exception as e:
            print(f"LSTMModel unavailable: {e}")

        try:
            from .cnn_model import CNNModel
            self.models.append(CNNModel(lookback=lookback))
            self.model_names.append("CNN")
        except Exception as e:
            print(f"CNNModel unavailable: {e}")

    def predict(self, df, news):
        """Average predictions from all available models."""
        if not self.models:
            return {"signal": "HOLD", "confidence": 0.0, "predicted_change": 0.0}

        ups = []
        dns = []
        for m in self.models:
            try:
                from .lstm_model import LSTMModel
                from .cnn_model import CNNModel
                if isinstance(m, (LSTMModel, CNNModel)):
                    from app.models.feature_builder import build_features  # DEPRECATED
                    feats = build_features(df, news)
                    if feats.empty:
                        continue
                    proba = m.predict_proba(feats)
                    if len(proba) == 0:
                        continue
                    p1 = proba[-1, 1]
                    ups.append(p1)
                    dns.append(1 - p1)
                else:
                    out = m.predict(df, news)
                    if out["signal"] == "HOLD":
                        continue
                    p1 = out["confidence"] / 100.0
                    if out["signal"] == "SELL":
                        p1 = 1 - p1
                    ups.append(p1)
                    dns.append(1 - p1)
            except Exception as e:
                print(f"Model {type(m).__name__} prediction failed: {e}")
                continue

        if not ups:
            return {"signal": "HOLD", "confidence": 0.0, "predicted_change": 0.0}

        avg_up = np.mean(ups)
        avg_dn = np.mean(dns)
        signal = "BUY" if avg_up > avg_dn else "SELL"
        return {
            "signal": signal,
            "confidence": max(avg_up, avg_dn) * 100,
            "predicted_change": (avg_up - avg_dn) * 100,
        }
