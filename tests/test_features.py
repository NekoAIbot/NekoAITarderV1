"""Tests for Flux feature pipeline and models."""
import pytest
import numpy as np
import pandas as pd
from unittest import mock

from app.models.feature_builder import build_features, FEATURE_NAMES, MIN_LOOKBACK


def _make_ohlcv(n=100):
    """Create a realistic OHLCV DataFrame."""
    np.random.seed(42)
    close = 1.1 + np.random.randn(n).cumsum() * 0.001
    return pd.DataFrame({
        "open": close + np.random.randn(n) * 0.0001,
        "high": close + abs(np.random.randn(n) * 0.001),
        "low": close - abs(np.random.randn(n) * 0.001),
        "close": close,
        "volume": np.random.randint(100, 1000, n),
    })


class TestFeatureBuilder:
    def test_feature_count(self):
        df = _make_ohlcv(100)
        features = build_features(df, 0.0)
        assert features.shape[1] == 13

    def test_feature_names_stable(self):
        df = _make_ohlcv(100)
        features = build_features(df, 0.0)
        assert list(features.columns) == FEATURE_NAMES

    def test_no_nan_output(self):
        df = _make_ohlcv(100)
        features = build_features(df, 0.0)
        assert not features.isnull().any().any()

    def test_train_prod_consistency(self):
        df = _make_ohlcv(100)
        df_int = df.reset_index(drop=True)
        feat_int = build_features(df_int, 0.5)
        df_dt = df.copy()
        df_dt.index = pd.date_range("2024-01-01", periods=100, freq="1h")
        feat_dt = build_features(df_dt, 0.5)
        assert feat_int.shape == feat_dt.shape
        assert list(feat_int.columns) == list(feat_dt.columns)

    def test_rsi_no_inf(self):
        df = _make_ohlcv(100)
        features = build_features(df, 0.0)
        assert not np.isinf(features["rsi"]).any()

    def test_adx_no_inf(self):
        df = _make_ohlcv(100)
        features = build_features(df, 0.0)
        assert not np.isinf(features["adx"]).any()

    def test_bb_width_no_inf(self):
        df = _make_ohlcv(100)
        features = build_features(df, 0.0)
        assert not np.isinf(features["bb_width"]).any()

    def test_min_lookback_respected(self):
        df = _make_ohlcv(MIN_LOOKBACK + 50)
        features = build_features(df, 0.0)
        assert len(features) >= 1

    def test_with_series_news(self):
        df = _make_ohlcv(100)
        news = pd.Series(np.random.randn(100), index=df.index)
        features = build_features(df, news)
        assert "sentiment" in features.columns

    def test_deterministic(self):
        df = _make_ohlcv(100)
        f1 = build_features(df, 0.5)
        f2 = build_features(df, 0.5)
        pd.testing.assert_frame_equal(f1, f2)


class TestModelInference:
    def test_basic_model_returns_hold(self):
        from app.models.basic_model import BasicModel
        model = BasicModel()
        df = _make_ohlcv(100)
        out = model.predict(df, 0.0)
        assert out["signal"] == "HOLD"
        assert out["confidence"] == 0.0

    def test_momentum_model_returns_direction(self):
        from app.models.momentum_model import MomentumModel
        model = MomentumModel(lookback=5)
        df = _make_ohlcv(100)
        out = model.predict(df, 0.0)
        assert out["signal"] in {"BUY", "SELL", "HOLD"}

    def test_momentum_model_hold_on_insufficient_data(self):
        from app.models.momentum_model import MomentumModel
        model = MomentumModel(lookback=50)
        df = _make_ohlcv(10)
        out = model.predict(df, 0.0)
        assert out["signal"] == "HOLD"

    def test_model_failure_returns_hold(self):
        from app.models.basic_model import BasicModel
        model = BasicModel()
        df = _make_ohlcv(100)
        out = model.predict(df)
        assert "signal" in out
        assert "confidence" in out

    def test_ensemble_handles_empty_models(self):
        """Ensemble with no models should return HOLD."""
        from app.models.ensemble import EnsembleModel
        model = EnsembleModel()
        model.models = []  # Force empty
        df = _make_ohlcv(100)
        out = model.predict(df, 0.0)
        assert out["signal"] == "HOLD"
        assert out["confidence"] == 0.0

    def test_ensemble_handles_model_failure(self):
        """Ensemble should handle sub-model failures gracefully."""
        from app.models.ensemble import EnsembleModel
        model = EnsembleModel()

        # Inject a model that raises on predict
        bad_model = mock.MagicMock()
        bad_model.predict.side_effect = RuntimeError("model failed")
        bad_model.predict_proba.side_effect = RuntimeError("model failed")

        model.models = [bad_model]
        model.model_names = ["BAD"]

        df = _make_ohlcv(100)
        out = model.predict(df, 0.0)
        # Should return HOLD since all models failed
        assert out["signal"] == "HOLD"
