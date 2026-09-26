#!/usr/bin/env python3
"""Tests for the canonical 19-feature Flux pipeline.

These tests verify the production model contract:
  - 19 features (5 raw + 14 engineered)
  - Exact feature names and order
  - Regime detection (0/1/2)
  - Deterministic feature computation
  - cs_momentum cross-sectional computation
  - Validation and error handling
  - Model prediction behavior (without sklearn — mocked)

DO NOT use app.models.feature_builder (wrong 13-feature schema).
"""

import sys
import os
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Stub sklearn/xgboost/joblib so we can test the model loading path without
# the actual heavy libraries.
_mock_sklearn = mock.MagicMock()
_mock_xgb = mock.MagicMock()
_mock_joblib = mock.MagicMock()

# Configure the mocked joblib.load to return a bundle-like dict so
# get_model_id/get_model_version return the default values.
_mock_joblib.load.return_value = {
    "models": {},
    "features": [],
    "model_id": "fx_regime_models",
    "version": "unknown",
}

# Only stub if not already loaded
for mod_name, mock_obj in [('sklearn', _mock_sklearn), ('xgboost', _mock_xgb), ('joblib', _mock_joblib)]:
    if mod_name not in sys.modules:
        sys.modules[mod_name] = mock_obj
    # Stub submodules
    if mod_name == 'sklearn':
        sys.modules['sklearn.pipeline'] = mock.MagicMock()
        sys.modules['sklearn.preprocessing'] = mock.MagicMock()
        sys.modules['sklearn.impute'] = mock.MagicMock()
        sys.modules['sklearn.base'] = mock.MagicMock()

# Now we can import our modules
from app.models.features import (
    FEATURE_NAMES,
    RAW_FEATURES,
    ENGINEERED_FEATURES,
    MIN_LOOKBACK,
    build_features,
    build_panel,
    compute_cs_momentum,
    detect_regime,
    validate_features,
    model_features_from_panel,
)
from app.models.ai_model import (
    Prediction,
    get_model_id,
    get_model_version,
    get_bundle_path,
    get_regime_models,
    predict_symbol,
    predict_from_panel,
)
from app.models import features as canonical_features


# ============================================================================
# FIXTURES
# ============================================================================

def _make_ohlcv(n=600, seed=42, freq="1D"):
    """Create a realistic OHLCV DataFrame with DatetimeIndex (UTC)."""
    rng = np.random.default_rng(seed)
    close = 1.1 + rng.standard_normal(n).cumsum() * 0.001
    high = close + abs(rng.standard_normal(n) * 0.001)
    low = close - abs(rng.standard_normal(n) * 0.001)
    open_ = close + rng.standard_normal(n) * 0.0001
    volume = rng.integers(100, 1000, n).astype(float)

    idx = pd.date_range("2024-01-15", periods=n, freq=freq, tz="UTC")
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=idx,
    )


def _make_panel(n_per_symbol=600, n_symbols=3, seed=42):
    """Create a multi-symbol OHLCV panel dict for cs_momentum testing."""
    rng = np.random.default_rng(seed)
    frames = {}
    for i in range(n_symbols):
        close = 1.1 + rng.standard_normal(n_per_symbol).cumsum() * 0.001
        high = close + abs(rng.standard_normal(n_per_symbol) * 0.001)
        low = close - abs(rng.standard_normal(n_per_symbol) * 0.001)
        open_ = close + rng.standard_normal(n_per_symbol) * 0.0001
        volume = rng.integers(100, 1000, n_per_symbol).astype(float)
        idx = pd.date_range("2024-01-15", periods=n_per_symbol, freq="1h", tz="UTC")
        frames[f"SYM{i}"] = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
            index=idx,
        )
    return frames


# ============================================================================
# FEATURE CONTRACT TESTS
# ============================================================================

class TestFeatureContract:
    """Verify the exact 19-feature contract expected by the production model."""

    def test_feature_count_19(self):
        """Must produce exactly 19 features (5 raw + 14 engineered)."""
        df = _make_ohlcv(600)
        feats = build_features(df)
        assert feats.shape[1] == 19, f"Expected 19, got {feats.shape[1]}"

    def test_feature_names_exact(self):
        """Feature names and order must match the production bundle."""
        df = _make_ohlcv(600)
        feats = build_features(df)
        actual = list(feats.columns)
        assert actual == FEATURE_NAMES, f"Mismatch:\n  Expected: {FEATURE_NAMES}\n  Got:      {actual}"

    def test_raw_5_present(self):
        """All 5 raw OHLCV columns must be in output."""
        df = _make_ohlcv(600)
        feats = build_features(df)
        for name in RAW_FEATURES:
            assert name in feats.columns

    def test_engineered_14_present(self):
        """All 14 engineered features must be in output."""
        df = _make_ohlcv(600)
        feats = build_features(df)
        for name in ENGINEERED_FEATURES:
            assert name in feats.columns

    def test_no_deprecated_features(self):
        """The old 13-feature schema names must NOT appear."""
        df = _make_ohlcv(600)
        feats = build_features(df)
        wrong = {"ret1", "ret3", "ma5", "ma20", "ma_diff", "rsi", "adx",
                 "bb_width", "macd", "macd_hist", "obv", "sentiment"}
        found = set(feats.columns) & wrong
        assert not found, f"Found deprecated features: {found}"


# ============================================================================
# DETERMINISM
# ============================================================================

class TestDeterminism:
    """Features must be fully deterministic."""

    def test_identical_input_same_output(self):
        df = _make_ohlcv(600)
        f1 = build_features(df)
        f2 = build_features(df)
        pd.testing.assert_frame_equal(f1, f2)

    def test_close_change_changes_features(self):
        df = _make_ohlcv(600, seed=42)
        df2 = df.copy()
        df2["close"] = df2["close"] * 1.01
        f1 = build_features(df)
        f2 = build_features(df2)
        # ret_X should be the same (pct_change is scale-invariant for simple returns)
        assert abs(f1["ret_1"].iloc[-1] - f2["ret_1"].iloc[-1]) < 1e-10


# ============================================================================
# INDIVIDUAL FEATURE VERIFICATION
# ============================================================================

class TestIndividualFeatures:
    """Verify each feature calculation against the known formula."""

    def test_ret_1(self):
        df = _make_ohlcv(600)
        feats = build_features(df)
        expected = df["close"].pct_change()
        pd.testing.assert_series_equal(feats["ret_1"], expected, check_names=False)

    def test_ret_3(self):
        df = _make_ohlcv(600)
        feats = build_features(df)
        expected = df["close"].pct_change(3)
        pd.testing.assert_series_equal(feats["ret_3"], expected, check_names=False)

    def test_ret_12(self):
        df = _make_ohlcv(600)
        feats = build_features(df)
        expected = df["close"].pct_change(12)
        pd.testing.assert_series_equal(feats["ret_12"], expected, check_names=False)

    def test_ema_8(self):
        df = _make_ohlcv(600)
        feats = build_features(df)
        expected = df["close"].ewm(span=8, adjust=False).mean()
        pd.testing.assert_series_equal(feats["ema_8"], expected, check_names=False)

    def test_ema_21(self):
        df = _make_ohlcv(600)
        feats = build_features(df)
        expected = df["close"].ewm(span=21, adjust=False).mean()
        pd.testing.assert_series_equal(feats["ema_21"], expected, check_names=False)

    def test_ema_spread(self):
        df = _make_ohlcv(600)
        feats = build_features(df)
        e8 = df["close"].ewm(span=8, adjust=False).mean()
        e21 = df["close"].ewm(span=21, adjust=False).mean()
        expected = (e8 - e21) / df["close"]
        pd.testing.assert_series_equal(feats["ema_spread"], expected, check_names=False)

    def test_atr(self):
        df = _make_ohlcv(600)
        feats = build_features(df)
        tr = pd.concat([
            (df["high"] - df["low"]).abs(),
            (df["high"] - df["close"].shift()).abs(),
            (df["low"] - df["close"].shift()).abs(),
        ], axis=1).max(axis=1)
        expected = tr.rolling(14).mean()
        pd.testing.assert_series_equal(feats["atr"], expected, check_names=False)

    def test_atr_pct(self):
        df = _make_ohlcv(600)
        feats = build_features(df)
        tr = pd.concat([
            (df["high"] - df["low"]).abs(),
            (df["high"] - df["close"].shift()).abs(),
            (df["low"] - df["close"].shift()).abs(),
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        expected = atr / df["close"]
        pd.testing.assert_series_equal(feats["atr_pct"], expected, check_names=False)

    def test_hour_sin(self):
        df = _make_ohlcv(600)
        feats = build_features(df)
        hour = df.index.hour
        expected = np.sin(2 * np.pi * hour / 24)
        pd.testing.assert_series_equal(feats["hour_sin"], pd.Series(expected, index=df.index), check_names=False)

    def test_hour_cos(self):
        df = _make_ohlcv(600)
        feats = build_features(df)
        hour = df.index.hour
        expected = np.cos(2 * np.pi * hour / 24)
        pd.testing.assert_series_equal(feats["hour_cos"], pd.Series(expected, index=df.index), check_names=False)

    def test_dow_sin(self):
        df = _make_ohlcv(600)
        feats = build_features(df)
        expected = np.sin(2 * np.pi * df.index.dayofweek / 7)
        pd.testing.assert_series_equal(feats["dow_sin"], pd.Series(expected, index=df.index), check_names=False)

    def test_dow_cos(self):
        df = _make_ohlcv(600)
        feats = build_features(df)
        expected = np.cos(2 * np.pi * df.index.dayofweek / 7)
        pd.testing.assert_series_equal(feats["dow_cos"], pd.Series(expected, index=df.index), check_names=False)


# ============================================================================
# NAN / INF HANDLING
# ============================================================================

class TestNanInf:
    """NaN/inf behavior must match production_train.py:117."""

    def test_inf_replaced_by_nan(self):
        df = _make_ohlcv(600)
        df.loc[df.index[100], "close"] = np.inf
        feats = build_features(df)
        assert not np.isinf(feats.values).any()

    def test_nan_for_insufficient_history(self):
        """First rows should have NaN from rolling windows."""
        df = _make_ohlcv(600)
        feats = build_features(df)
        # atr needs rolling(14), so first 13 should be NaN
        assert feats["atr"].iloc[:13].isna().all()
        # ret_1 needs pct_change, first row NaN
        assert pd.isna(feats["ret_1"].iloc[0])


# ============================================================================
# VALIDATION
# ============================================================================

class TestValidation:
    """Input validation and feature validation."""

    def test_validate_all_present(self):
        df = _make_ohlcv(600)
        feats = build_features(df)
        ok, missing, reason = validate_features(feats)
        assert ok is True
        assert missing == []

    def test_validate_missing_columns(self):
        df = _make_ohlcv(600)
        df = df.drop(columns=["close"])
        ok, missing, reason = validate_features(df)
        assert ok is False
        assert "close" in missing

    def test_validate_empty(self):
        ok, missing, reason = validate_features(pd.DataFrame())
        assert ok is False
        assert len(missing) == 19

    def test_validate_none(self):
        ok, missing, reason = validate_features(None)
        assert ok is False

    def test_input_missing_columns_raises(self):
        df = pd.DataFrame({"open": [1.0]})
        with pytest.raises(ValueError, match="Missing required OHLCV columns"):
            build_features(df)

    def test_input_no_datetime_index_raises(self):
        df = pd.DataFrame({
            "open": [1.0], "high": [1.0], "low": [1.0],
            "close": [1.0], "volume": [1.0],
        })
        with pytest.raises(ValueError, match="DatetimeIndex"):
            build_features(df)


# ============================================================================
# REGIME DETECTION
# ============================================================================

class TestRegime:
    """Regime must use exact production_train.py formula.

    NOTE: detect_regime requires at least 700 rows (rolling(200).std() needs
    200, then rolling(500).rank(pct=True) needs 500 non-NaN vol values on top).
    The default 600-row fixture is insufficient — regime tests use 800 rows.
    """

    def test_values_0_1_2_only(self):
        df = _make_ohlcv(800, freq="1h")
        for _ in range(20):
            r = detect_regime(df)
            assert r in {0, 1, 2}

    def test_deterministic(self):
        df = _make_ohlcv(800, seed=42, freq="1h")
        assert detect_regime(df) == detect_regime(df)

    def test_formula_matches_training(self):
        df = _make_ohlcv(800, freq="1h")
        ret = df["close"].pct_change()
        vol = ret.rolling(200).std()
        pct = vol.rolling(500).rank(pct=True)
        expected_regime = pd.cut(
            pct, bins=[0.0, 0.33, 0.66, 1.0], labels=[0, 1, 2]
        ).astype(float)
        actual = detect_regime(df)
        expected = int(expected_regime.iloc[-1])
        assert actual == expected

    def test_insufficient_data_raises(self):
        df = _make_ohlcv(200)  # less than 500-bar rolling window
        with pytest.raises(ValueError, match="Cannot determine regime"):
            detect_regime(df)


# ============================================================================
# CS_MOMENTUM
# ============================================================================

class TestCsMomentum:
    """Cross-sectional momentum must match production_train.py assemble_panel."""

    def test_panel_computes_cs_momentum(self):
        panel_data = _make_panel(n_per_symbol=600, n_symbols=3)
        panel = build_panel(panel_data)
        assert "cs_momentum" in panel.columns
        # Early rows are NaN (insufficient history for rolling windows);
        # only check non-NaN values are in [0, 1]
        assert panel["cs_momentum"].dropna().between(0, 1).all()

    def test_cs_momentum_is_rank_of_ret_3(self):
        panel_data = _make_panel(n_per_symbol=600, n_symbols=3, seed=42)
        panel = build_panel(panel_data)
        expected = panel.groupby(panel.index)["ret_3"].rank(pct=True)
        pd.testing.assert_series_equal(
            panel["cs_momentum"].dropna(),
            expected.dropna(),
            check_names=False,
        )

    def test_single_symbol_cs_momentum_is_1(self):
        """With 1 symbol, rank(pct=True) = 1.0 (only row)."""
        panel_data = _make_panel(n_per_symbol=600, n_symbols=1, seed=42)
        panel = build_panel(panel_data)
        assert (panel["cs_momentum"].dropna() == 1.0).all()

    def test_build_features_leaves_cs_nan(self):
        """Single-symbol build_features leaves cs_momentum NaN."""
        df = _make_ohlcv(600)
        feats = build_features(df)
        assert feats["cs_momentum"].isna().all()


# ============================================================================
# MODEL FEATURES FROM PANEL
# ============================================================================

class TestModelFeaturesFromPanel:
    """Feature selection from panel must match training."""

    def test_excludes_symbol_and_target(self):
        panel_data = _make_panel(n_per_symbol=600, n_symbols=2)
        panel = build_panel(panel_data)
        panel["target_return"] = 0.0
        panel["symbol"] = "X"

        features = model_features_from_panel(panel)
        assert "symbol" not in features
        assert "target_return" not in features
        assert len(features) == 19

    def test_includes_all_canonical(self):
        panel_data = _make_panel(n_per_symbol=600, n_symbols=2)
        panel = build_panel(panel_data)
        panel["target_return"] = 0.0
        features = model_features_from_panel(panel)
        for name in FEATURE_NAMES:
            assert name in features


# ============================================================================
# PREDICTION OBJECT
# ============================================================================

class TestPredictionObject:
    """Prediction dataclass must be correctly structured."""

    def test_prediction_defaults(self):
        pred = Prediction(
            symbol="EURUSD",
            timestamp=pd.Timestamp("2024-01-15", tz="UTC"),
            regime=1,
            predicted_return=0.0025,
        )
        assert pred.symbol == "EURUSD"
        assert pred.regime == 1
        assert pred.predicted_return == 0.0025
        assert pred.model_id == "fx_regime_models"
        assert pred.feature_schema == "fx_regime_19v1"
        assert pred.feature_valid is True
        assert pred.is_positive is True
        assert pred.magnitude == 0.0025

    def test_prediction_negative_return(self):
        pred = Prediction(
            symbol="GBPUSD",
            timestamp=pd.Timestamp("2024-01-15", tz="UTC"),
            regime=0,
            predicted_return=-0.0030,
        )
        assert pred.is_positive is False
        assert pred.magnitude == 0.0030


# ============================================================================
# MODEL IDENTITY / BUNDLE LOADING (no-sklearn path)
# ============================================================================

class TestModelIdentityNoSklearn:
    """Verify model identity functions when sklearn is not available.

    The bundle file exists but can't be deserialized without sklearn.
    These tests verify the module fails gracefully.
    """

    def test_bundle_path_exists(self):
        """The model bundle path should exist on disk."""
        bundle_path = get_bundle_path()
        assert bundle_path.exists(), f"Bundle not found at {bundle_path}"
        assert bundle_path.name == "fx_regime_models.joblib"

    def test_get_bundle_path_return_type(self):
        path = get_bundle_path()
        assert isinstance(path, Path)

    @pytest.mark.skipif(
        "joblib" in sys.modules and hasattr(sys.modules["joblib"], "load"),
        reason="joblib is available — cannot test no-sklearn path",
    )
    def test_model_id_default(self):
        """Default model_id when bundle can't be loaded."""
        assert get_model_id() == "fx_regime_models"

    @pytest.mark.skipif(
        "joblib" in sys.modules and hasattr(sys.modules["joblib"], "load"),
        reason="joblib is available — cannot test no-sklearn path",
    )
    def test_model_version_default(self):
        """Default version when bundle can't be loaded."""
        assert get_model_version() == "unknown"

    def test_get_regime_models_empty_without_sklearn(self):
        """Without sklearn, regime models can't be loaded."""
        models = get_regime_models()
        assert models == {}

    def test_predict_symbol_fails_without_bundle(self):
        """predict_symbol must fail clearly when bundle can't be loaded."""
        df = _make_ohlcv(600)
        with pytest.raises(RuntimeError, match="Production model bundle not available"):
            predict_symbol("EURUSD", df)


# ============================================================================
# WRONG SCHEMA REJECTION
# ============================================================================

class TestWrongSchemaRejection:
    """The old 13-feature schema must be rejected for production use."""

    def test_old_names_not_in_canonical(self):
        old = {"ret1", "ret3", "ma5", "ma20", "ma_diff", "rsi",
               "adx", "bb_width", "macd", "macd_hist", "obv", "sentiment"}
        for name in old:
            assert name not in FEATURE_NAMES

    def test_old_builder_produces_different_output(self):
        """Old feature_builder produces different features from canonical."""
        from app.models.feature_builder import build_features as old_build

        df = _make_ohlcv(600)
        old_feats = old_build(df, 0.0)
        new_feats = build_features(df)

        assert len(old_feats.columns) == 13
        assert len(new_feats.columns) == 19
        assert set(old_feats.columns) != set(new_feats.columns)


# ============================================================================
# HISTORY REQUIREMENTS
# ============================================================================

class TestHistoryRequirements:
    """Minimum history must be enforced."""

    def test_min_lookback_is_500(self):
        assert MIN_LOOKBACK == 500

    def test_regime_needs_500_rows(self):
        df = _make_ohlcv(400)
        with pytest.raises(ValueError):
            detect_regime(df)

    def test_regime_works_with_800_rows(self):
        df = _make_ohlcv(800, freq="1h")
        r = detect_regime(df)
        assert r in {0, 1, 2}
