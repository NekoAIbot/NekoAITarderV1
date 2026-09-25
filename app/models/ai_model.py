# app/models/ai_model.py
"""XGBoost-based momentum model for Flux.

Uses the canonical feature pipeline from feature_builder.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import joblib

from .feature_builder import build_features

MODEL_DIR = Path(__file__).parent / "models"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_FILE = MODEL_DIR / "xgb_model.joblib"


class MomentumModel:
    """XGBoost classifier for next-bar direction prediction."""

    def __init__(self):
        from xgboost import XGBClassifier
        self.lookback = 20

        if MODEL_FILE.exists():
            self.pipeline = joblib.load(MODEL_FILE)
        else:
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import Pipeline
            self.pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", XGBClassifier(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    tree_method="hist",
                    n_jobs=-1,
                    use_label_encoder=False,
                    eval_metric="logloss"
                )),
            ])

    def fit(self, df: pd.DataFrame, news):
        """Train the model on historical data."""
        df2 = df.reset_index(drop=True).copy()
        n = len(df2)

        # Align news
        if isinstance(news, pd.Series):
            vals = news.values
        else:
            vals = np.full(n, news)

        if len(vals) < n:
            vals = np.concatenate([vals, np.zeros(n - len(vals))])
        else:
            vals = vals[:n]

        news_s = pd.Series(vals, index=df2.index)

        # Target: next-bar direction
        df2["target"] = (df2["close"].shift(-1) > df2["close"]).astype(int)
        df2.dropna(inplace=True)

        X = build_features(df2, news_s)
        y = df2.loc[X.index, "target"]

        self.pipeline.fit(X, y)
        joblib.dump(self.pipeline, MODEL_FILE)

    def predict(self, df: pd.DataFrame, news=0.0):
        """Predict next-bar direction.

        Fails closed: if features contain NaN/inf or the feature set is empty,
        returns HOLD rather than guessing.
        """
        df2 = df.reset_index(drop=True).copy()
        n = len(df2)
        news_s = pd.Series([news] * n, index=df2.index)

        feats = build_features(df2, news_s)
        if feats.empty:
            return {"signal": "HOLD", "confidence": 0.0, "predicted_change": 0.0}

        # P9: Validate features before prediction — reject NaN/inf
        last = feats.iloc[[-1]]
        if not np.isfinite(last.values).all():
            return {
                "signal": "HOLD",
                "confidence": 0.0,
                "predicted_change": 0.0,
                "feature_valid": False,
            }

        proba = self.pipeline.predict_proba(last)[0]
        up, dn = proba[1], proba[0]
        sig = "BUY" if up > dn else "SELL"
        return {
            "signal": sig,
            "confidence": max(up, dn) * 100,
            "predicted_change": (up - dn) * 100,
            "feature_valid": True,
        }


__all__ = ["MomentumModel"]
