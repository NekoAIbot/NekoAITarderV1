# app/models/dense_nn_model.py
"""Dense neural network model for Flux."""
import numpy as np
import pandas as pd
from pathlib import Path

from app.models.feature_builder import build_features  # DEPRECATED — uses wrong 13-feature schema

MODEL_DIR = Path(__file__).parent / "models"
MODEL_FILE = MODEL_DIR / "dense_model.h5"


class DenseNNModel:
    def __init__(self, lookback=20):
        self.lookback = lookback
        self.model = None
        self._try_load()

    def _try_load(self):
        """Load model if available, otherwise mark as untrained."""
        try:
            from tensorflow.keras.models import load_model
            if MODEL_FILE.exists():
                self.model = load_model(MODEL_FILE)
        except ImportError:
            pass  # TF not available

    def _prepare(self, df, news):
        """Prepare features and targets."""
        feat = build_features(df, news)
        if feat.empty:
            return np.array([]), np.array([])

        # Target: next-bar price direction
        df2 = df.reset_index(drop=True).copy()
        df2["target"] = (df2["close"].shift(-1) > df2["close"]).astype(int)
        df2.dropna(inplace=True)

        # Align features with targets
        common_idx = feat.index.intersection(df2.index)
        feat = feat.loc[common_idx]
        y = df2.loc[common_idx, "target"].values

        X = []
        for i in range(self.lookback, len(feat)):
            X.append(feat.iloc[i - self.lookback:i].values)

        return np.array(X), y[self.lookback:]

    def fit(self, df, news):
        """Train the model."""
        try:
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import Flatten, Dense, Dropout
        except ImportError:
            raise RuntimeError("TensorFlow required for DenseNNModel training")

        X, y = self._prepare(df, news)
        if len(X) == 0:
            raise ValueError("Not enough data for training")

        MODEL_DIR.mkdir(exist_ok=True)
        n_features = X.shape[2]

        self.model = Sequential([
            Flatten(input_shape=(self.lookback, n_features)),
            Dense(128, activation="relu"),
            Dropout(0.2),
            Dense(64, activation="relu"),
            Dropout(0.2),
            Dense(1, activation="sigmoid")
        ])
        self.model.compile("adam", "binary_crossentropy", metrics=["accuracy"])
        self.model.fit(X, y, validation_split=0.2, epochs=10, batch_size=32, verbose=0)
        self.model.save(MODEL_FILE)

    def predict(self, df, news):
        """Predict direction. Returns dict with signal/confidence/predicted_change."""
        if self.model is None:
            return {"signal": "HOLD", "confidence": 0.0, "predicted_change": 0.0}

        feat = build_features(df, news)
        if len(feat) < self.lookback:
            return {"signal": "HOLD", "confidence": 0.0, "predicted_change": 0.0}

        X = feat.iloc[-self.lookback:].values.reshape(1, self.lookback, -1)
        p = float(self.model.predict(X, verbose=0)[0][0])
        sig = "BUY" if p > 0.5 else "SELL"
        return {"signal": sig, "confidence": p * 100, "predicted_change": (p - 0.5) * 200}
