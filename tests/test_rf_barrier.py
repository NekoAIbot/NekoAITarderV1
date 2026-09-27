"""
Tests for the RF Barrier Champion Adapter.

Run in Debian proot where sklearn + pandas + joblib are available:
    python3 -m pytest tests/test_rf_barrier.py -q --tb=short

Or directly:
    python3 tests/test_rf_barrier.py
"""
import sys
import os
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime, timezone

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from app.models.rf_barrier import (
    RFBarrierPrediction,
    RBasedTradeLevels,
    build_features_and_context,
    predict_symbol,
    predict_all,
    compute_trade_levels,
    get_model_id,
    get_model_version,
    get_artifact_path,
    get_supported_symbols,
    is_champion,
    get_model_description,
    PROB_THRESHOLD,
    TP_MULT,
    SL_MULT,
    HOLD_BARS,
    ATR_PERIOD,
    SMA_PERIOD,
    FEATURE_COLUMNS,
    SUPPORTED_SYMBOLS,
    _load_bundle,
    _models,
    _bundle_loaded,
    PROJECT_ROOT as RF_PROJECT_ROOT,
    RF_ARTIFACT_PATH,
)


# ============================================================================
# Fixtures
# ============================================================================

def make_daily_ohlcv(
    symbol: str = "EURUSD",
    n_bars: int = 200,
    start_date: str = "2024-01-01",
    price: float = 1.1000,
    daily_drift: float = 0.0001,
    daily_vol: float = 0.005,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic daily OHLCV data for testing.

    Produces realistic-looking daily data with open, high, low, close.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=n_bars, freq="D")
    # Generate close prices as random walk
    returns = rng.normal(daily_drift, daily_vol, size=n_bars)
    close = price * np.cumprod(1 + returns)
    # Open = previous close
    open_ = np.concatenate([[price], close[:-1]])
    # High/Low around open-close range
    daily_range = np.abs(close - open_) + rng.uniform(0, daily_vol * price, size=n_bars)
    high = np.maximum(open_, close) + rng.uniform(0, daily_range * 0.5, size=n_bars)
    low = np.minimum(open_, close) - rng.uniform(0, daily_range * 0.5, size=n_bars)
    volume = rng.uniform(100000, 10000000, size=n_bars)

    df = pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=dates,
    )
    return df


def make_ohlcv_with_atr(
    symbol: str = "EURUSD",
    n_bars: int = 200,
    start_date: str = "2024-01-01",
    price: float = 1.1000,
    atr_value: float = 0.0010,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate daily OHLC data with a known ATR for trade level testing."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=n_bars, freq="D")
    close = price + rng.uniform(-atr_value * 0.5, atr_value * 0.5, size=n_bars)
    close = np.cumsum(close)  # random walk
    close = close - close[0] + price  # re-center
    open_ = np.concatenate([[price], close[:-1]])
    high = np.maximum(open_, close) + rng.uniform(atr_value * 0.3, atr_value * 0.8, size=n_bars)
    low = np.minimum(open_, close) - rng.uniform(atr_value * 0.3, atr_value * 0.8, size=n_bars)
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close},
        index=dates,
    )
    return df


@pytest.fixture(scope="session")
def rf_bundle():
    """Load the RF barrier model artifact once per session."""
    assert RF_ARTIFACT_PATH.exists(), f"Artifact not found: {RF_ARTIFACT_PATH}"
    bundle = joblib.load(RF_ARTIFACT_PATH)
    return bundle


@pytest.fixture(scope="session")
def rf_models(rf_bundle):
    """Extract per-symbol models from the bundle."""
    return rf_bundle["models"]


@pytest.fixture(scope="session")
def eurusd_df():
    """Daily EURUSD data for inference tests."""
    return make_daily_ohlcv("EURUSD", n_bars=200, price=1.1000, seed=42)


@pytest.fixture(scope="session")
def xauusd_df():
    """Daily XAUUSD data for inference tests."""
    return make_daily_ohlcv("XAUUSD", n_bars=200, price=2000.0, daily_vol=0.012, seed=42)


# ============================================================================
# A. Artifact Tests
# ============================================================================

class TestArtifact:
    """Verify the RF barrier artifact loads and has the correct structure."""

    def test_artifact_exists(self):
        assert RF_ARTIFACT_PATH.exists(), f"Missing: {RF_ARTIFACT_PATH}"
        assert RF_ARTIFACT_PATH.stat().st_size > 1_000_000, "Artifact too small"

    def test_artifact_type(self, rf_bundle):
        assert isinstance(rf_bundle, dict), f"Expected dict, got {type(rf_bundle)}"
        assert "models" in rf_bundle, "Missing 'models' key"
        assert "config" in rf_bundle, "Missing 'config' key"
        assert "model_version" in rf_bundle, "Missing 'model_version' key"
        assert "frozen_at" in rf_bundle, "Missing 'frozen_at' key"

    def test_model_version(self, rf_bundle):
        assert rf_bundle["model_version"] == "FLUX-RF-BARRIER-v1.0"

    def test_frozen_at(self, rf_bundle):
        assert rf_bundle["frozen_at"] == "2026-09-20"

    def test_models_is_dict(self, rf_bundle):
        models = rf_bundle["models"]
        assert isinstance(models, dict), f"Expected dict, got {type(models)}"
        assert len(models) > 0, "No models in artifact"

    def test_model_type(self, rf_models):
        for sym, model in rf_models.items():
            from sklearn.ensemble import RandomForestClassifier
            assert isinstance(model, RandomForestClassifier), (
                f"{sym}: expected RandomForestClassifier, got {type(model).__name__}"
            )

    def test_model_params(self, rf_models):
        for sym, model in rf_models.items():
            assert model.n_estimators == 100, f"{sym}: n_estimators={model.n_estimators}"
            assert model.max_depth == 6, f"{sym}: max_depth={model.max_depth}"
            assert model.min_samples_leaf == 10, f"{sym}: min_samples_leaf={model.min_samples_leaf}"
            assert model.random_state == 42, f"{sym}: random_state={model.random_state}"

    def test_feature_count(self, rf_models):
        for sym, model in rf_models.items():
            assert model.n_features_in_ == 2, (
                f"{sym}: expected 2 features, got {model.n_features_in_}"
            )

    def test_feature_names(self, rf_models):
        """Feature names must be ['ret1', 'ret5'] if the attribute exists."""
        for sym, model in rf_models.items():
            if hasattr(model, "feature_names_in_"):
                names = list(model.feature_names_in_)
                assert names == ["ret1", "ret5"], (
                    f"{sym}: expected ['ret1', 'ret5'], got {names}"
                )
            # If the attribute doesn't exist (older sklearn), verify n_features_in_ == 2
            assert model.n_features_in_ == 2, (
                f"{sym}: expected 2 features, got {model.n_features_in_}"
            )

    def test_classes(self, rf_models):
        for sym, model in rf_models.items():
            assert list(model.classes_) == [0, 1], (
                f"{sym}: expected classes [0, 1], got {list(model.classes_)}"
            )

    def test_no_pipeline(self, rf_models):
        """Verify models are bare classifiers, not pipelines."""
        for sym, model in rf_models.items():
            assert not hasattr(model, "steps"), (
                f"{sym}: model has 'steps' attribute — appears to be a Pipeline"
            )

    def test_no_scaler_embedded(self, rf_models):
        """Verify no StandardScaler is embedded in the model."""
        for sym, model in rf_models.items():
            assert not hasattr(model, "mean_"), (
                f"{sym}: model has 'mean_' — appears to have scaler embedded"
            )


# ============================================================================
# B. Feature Tests
# ============================================================================

class TestFeatures:
    """Verify feature computation matches the frozen model contract."""

    def test_ret1_calculation(self):
        """ret1 = close[-1] / close[-2] - 1."""
        df = make_daily_ohlcv(n_bars=60, price=1.1000, seed=123)
        ctx = build_features_and_context(df)
        assert ctx["valid"]
        expected_ret1 = df["close"].iloc[-1] / df["close"].iloc[-2] - 1.0
        assert abs(ctx["ret1"] - expected_ret1) < 1e-12, (
            f"ret1 mismatch: {ctx['ret1']} vs {expected_ret1}"
        )

    def test_ret5_calculation(self):
        """ret5 = close[-1] / close[-6] - 1."""
        df = make_daily_ohlcv(n_bars=60, price=1.1000, seed=123)
        ctx = build_features_and_context(df)
        assert ctx["valid"]
        expected_ret5 = df["close"].iloc[-1] / df["close"].iloc[-6] - 1.0
        assert abs(ctx["ret5"] - expected_ret5) < 1e-12, (
            f"ret5 mismatch: {ctx['ret5']} vs {expected_ret5}"
        )

    def test_no_lookahead(self, eurusd_df):
        """Features must not use future data. Verify ret1/ret5 use only past closes."""
        df = eurusd_df.copy()
        ctx = build_features_and_context(df)
        assert ctx["valid"]
        # ret1 uses close[-1] and close[-2] — no future data
        # ret5 uses close[-1] and close[-6] — no future data
        # Verify by recomputing with known close values
        c = df["close"].values
        expected_ret1 = c[-1] / c[-2] - 1.0
        expected_ret5 = c[-1] / c[-6] - 1.0
        assert abs(ctx["ret1"] - expected_ret1) < 1e-12
        assert abs(ctx["ret5"] - expected_ret5) < 1e-12

    def test_insufficient_history_rejected(self):
        """DataFrame with < 55 bars must be rejected."""
        df = make_daily_ohlcv(n_bars=30, price=1.1000, seed=42)
        ctx = build_features_and_context(df)
        assert not ctx["valid"]
        assert ctx.get("reason") == "insufficient_data"

    def test_nan_features_rejected(self):
        """DataFrame with NaN in recent closes must be rejected."""
        df = make_daily_ohlcv(n_bars=60, price=1.1000, seed=42)
        df.iloc[-1, df.columns.get_loc("close")] = np.nan
        ctx = build_features_and_context(df)
        assert not ctx["valid"]
        assert ctx.get("reason") == "nan_features"

    def test_feature_order(self, eurusd_df):
        """Features must be [ret1, ret5] in that order."""
        ctx = build_features_and_context(eurusd_df)
        assert ctx["valid"]
        features = ctx["features"]
        assert features.shape == (1, 2)
        # Verify feature order by comparing against known computation
        c = eurusd_df["close"].values
        expected = np.array([[c[-1] / c[-2] - 1.0, c[-1] / c[-6] - 1.0]])
        assert np.allclose(features, expected, rtol=1e-10), (
            f"Feature order mismatch: {features} vs {expected}"
        )

    def test_features_match_config(self, rf_bundle):
        """Feature columns must match frozen_model_config.json."""
        config = rf_bundle.get("config", {})
        assert config.get("features") == ["ret1", "ret5"]


# ============================================================================
# C. Probability Tests
# ============================================================================

class TestProbability:
    """Verify predict_proba is called correctly and positive class is selected."""

    def test_predict_proba_called(self, rf_models, eurusd_df):
        """Model predict_proba must be callable and return valid probabilities."""
        model = rf_models["EURUSD"]
        ctx = build_features_and_context(eurusd_df)
        assert ctx["valid"]
        X = ctx["features"]
        proba = model.predict_proba(X)
        assert proba.shape == (1, 2), f"Expected shape (1, 2), got {proba.shape}"
        assert 0 <= proba[0, 0] <= 1
        assert 0 <= proba[0, 1] <= 1
        assert abs(proba[0, 0] + proba[0, 1] - 1.0) < 1e-10

    def test_positive_class_selection(self, rf_models, eurusd_df):
        """Positive class probability must come from column 1 (classes_[1] = 1)."""
        model = rf_models["EURUSD"]
        assert list(model.classes_) == [0, 1]
        ctx = build_features_and_context(eurusd_df)
        assert ctx["valid"]
        X = ctx["features"]
        proba = model.predict_proba(X)[0]
        # classes_[0]=0, classes_[1]=1 → column 1 = P(class=1)
        prob_barrier = proba[1]
        prob_fail = proba[0]
        # Verify the prediction object uses the correct column
        pred = predict_symbol("EURUSD", eurusd_df)
        assert pred is not None
        assert abs(pred.probability_barrier - prob_barrier) < 1e-12
        assert abs(pred.probability_fail - prob_fail) < 1e-12

    def test_probability_sum_to_one(self, rf_models, eurusd_df):
        """predict_proba probabilities must sum to 1."""
        model = rf_models["EURUSD"]
        ctx = build_features_and_context(eurusd_df)
        assert ctx["valid"]
        proba = model.predict_proba(ctx["features"])[0]
        assert abs(proba[0] + proba[1] - 1.0) < 1e-10

    def test_prediction_contains_probability(self, eurusd_df):
        """RFBarrierPrediction must contain the probability from predict_proba."""
        pred = predict_symbol("EURUSD", eurusd_df)
        assert pred is not None
        assert 0 <= pred.probability_barrier <= 1
        assert 0 <= pred.probability_fail <= 1
        assert abs(pred.probability_barrier + pred.probability_fail - 1.0) < 1e-10

    def test_prediction_is_deterministic(self, rf_models, eurusd_df):
        """Same input must produce same probability (RF is deterministic with fixed seed)."""
        model = rf_models["EURUSD"]
        ctx = build_features_and_context(eurusd_df)
        X = ctx["features"]
        p1 = model.predict_proba(X)[0, 1]
        p2 = model.predict_proba(X)[0, 1]
        assert p1 == p2


# ============================================================================
# D. Threshold Tests
# ============================================================================

class TestThreshold:
    """Verify the probability threshold is exactly 0.55."""

    def test_threshold_value(self):
        assert PROB_THRESHOLD == 0.55

    def test_threshold_in_prediction(self, eurusd_df):
        pred = predict_symbol("EURUSD", eurusd_df)
        assert pred is not None
        assert pred.threshold == 0.55

    def test_eligible_above_threshold(self, rf_models, eurusd_df):
        """Signal must be eligible when probability > 0.55 AND trend filter passes."""
        model = rf_models["EURUSD"]
        ctx = build_features_and_context(eurusd_df)
        proba = model.predict_proba(ctx["features"])[0, 1]
        pred = predict_symbol("EURUSD", eurusd_df)
        if pred.eligible:
            assert pred.probability_barrier > 0.55
            assert pred.trend_pass

    def test_threshold_exactly_055_from_config(self, rf_bundle):
        """Threshold in frozen_model_config.json must be 0.55."""
        config = rf_bundle.get("config", {})
        assert config.get("prob_threshold") == 0.55


# ============================================================================
# E. Trend Filter Tests
# ============================================================================

class TestTrendFilter:
    """Verify SMA50 trend filter behavior."""

    def test_sma50_calculation(self, eurusd_df):
        """SMA50 = mean of last 50 closes."""
        ctx = build_features_and_context(eurusd_df)
        assert ctx["valid"]
        expected_sma = eurusd_df["close"].iloc[-50:].mean()
        assert abs(ctx["sma50"] - expected_sma) < 1e-12, (
            f"SMA50 mismatch: {ctx['sma50']} vs {expected_sma}"
        )

    def test_price_above_sma50(self, eurusd_df):
        """When close > SMA50, trend_pass must be True."""
        # Use a DataFrame where close is clearly above SMA50
        df = make_daily_ohlcv(n_bars=60, price=1.1000, daily_drift=0.002, seed=42)
        ctx = build_features_and_context(df)
        assert ctx["valid"]
        assert ctx["close"] > ctx["sma50"]
        assert ctx["trend_pass"] is True

    def test_price_below_sma50(self):
        """When close <= SMA50, trend_pass must be False."""
        # Force close below SMA50 by creating data where the last 50 bars
        # trend upward but the very last bar drops significantly below the mean.
        rng = np.random.default_rng(99)
        dates = pd.date_range(start="2024-01-01", periods=60, freq="D")
        close = np.full(60, 1.1000)
        # First 50 bars: steady upward drift
        for i in range(1, 51):
            close[i] = close[i-1] + rng.uniform(0.0005, 0.002)
        # Last 10 bars: sharp drop so close[-1] < mean of last 50
        for i in range(51, 60):
            close[i] = close[i-1] - rng.uniform(0.003, 0.005)
        open_ = np.concatenate([[1.1000], close[:-1]])
        high = close + rng.uniform(0, 0.002, size=60)
        low = close - rng.uniform(0, 0.002, size=60)
        df = pd.DataFrame(
            {
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
            },
            index=dates,
        )
        ctx = build_features_and_context(df)
        assert ctx["valid"]
        sma50 = df["close"].iloc[-50:].mean()
        assert ctx["close"] <= sma50, (
            f"Expected close ({ctx['close']:.6f}) <= SMA50 ({sma50:.6f})"
        )
        assert ctx["trend_pass"] is False

    def test_trend_filter_in_prediction(self, eurusd_df):
        """Prediction must include trend_pass flag."""
        pred = predict_symbol("EURUSD", eurusd_df)
        assert pred is not None
        assert isinstance(pred.trend_pass, bool)

    def test_below_sma50_rejected(self, rf_models):
        """When close <= SMA50, signal must NOT be eligible regardless of probability."""
        # Create data with downtrend
        rng = np.random.default_rng(77)
        dates = pd.date_range(start="2024-01-01", periods=60, freq="D")
        close = 1.1000 + np.cumsum(rng.normal(-0.003, 0.002, size=60))
        df = pd.DataFrame(
            {
                "open": np.concatenate([[1.1000], close[:-1]]),
                "high": close + rng.uniform(0, 0.002, size=60),
                "low": close - rng.uniform(0, 0.002, size=60),
                "close": close,
            },
            index=dates,
        )
        pred = predict_symbol("EURUSD", df)
        assert pred is not None
        assert pred.trend_pass is False
        assert pred.eligible is False
        assert "trend_filter_fail" in pred.eligible_reason

    def test_sma_period_matches_config(self, rf_bundle):
        """SMA period must be 50 per config."""
        # The config says "close > SMA50"
        assert SMA_PERIOD == 50


# ============================================================================
# F. Trade Level Tests
# ============================================================================

class TestTradeLevels:
    """Verify R-based trade level computation."""

    def test_r_definition_atr14_shift1(self, rf_bundle):
        """R = ATR(14).shift(1) per training code and config."""
        # The config explicitly states: "ATR(14) — Average True Range over 14 bars,
        # shifted by 1 to avoid lookahead"
        config = rf_bundle.get("config", {})
        # The training code uses: atr = tr.rolling(14).mean().shift(1)
        # This is the authoritative definition
        assert ATR_PERIOD == 14

    def test_tp_formula(self):
        """TP = Entry + 0.5 * R."""
        levels = compute_trade_levels(current_price=1.1000, atr=0.0010)
        expected_tp = 1.1000 + 0.5 * 0.0010
        assert abs(levels.tp - expected_tp) < 1e-12, (
            f"TP mismatch: {levels.tp} vs {expected_tp}"
        )

    def test_sl_formula(self):
        """SL = Entry - 1.0 * R."""
        levels = compute_trade_levels(current_price=1.1000, atr=0.0010)
        expected_sl = 1.1000 - 1.0 * 0.0010
        assert abs(levels.sl - expected_sl) < 1e-12, (
            f"SL mismatch: {levels.sl} vs {expected_sl}"
        )

    def test_tp_mult_default(self):
        """Default TP multiplier must be 0.5."""
        assert TP_MULT == 0.5

    def test_sl_mult_default(self):
        """Default SL multiplier must be 1.0."""
        assert SL_MULT == 1.0

    def test_hold_bars(self):
        """Hold bars must be 3."""
        assert HOLD_BARS == 3

    def test_trade_levels_structure(self):
        """RBasedTradeLevels must have all required fields."""
        levels = compute_trade_levels(current_price=1.1000, atr=0.0010)
        d = levels.to_dict()
        assert "entry" in d
        assert "tp" in d
        assert "sl" in d
        assert "r_value" in d
        assert "note" in d
        assert "PAPER/MANUAL" in d["note"]

    def test_atr_zero_rejected(self):
        """ATR <= 0 must raise ValueError."""
        with pytest.raises(ValueError, match="Invalid ATR"):
            compute_trade_levels(current_price=1.1000, atr=0.0)

    def test_atr_nan_rejected(self):
        """NaN ATR must raise ValueError."""
        with pytest.raises(ValueError, match="Invalid ATR"):
            compute_trade_levels(current_price=1.1000, atr=float("nan"))

    def test_levels_monotonic(self):
        """TP must be above entry, SL must be below entry."""
        levels = compute_trade_levels(current_price=1.1000, atr=0.0010)
        assert levels.tp > levels.entry
        assert levels.sl < levels.entry

    def test_levels_with_xauusd(self):
        """Trade levels must work for XAUUSD prices."""
        levels = compute_trade_levels(current_price=2000.0, atr=15.0)
        assert levels.tp == 2000.0 + 0.5 * 15.0
        assert levels.sl == 2000.0 - 1.0 * 15.0

    def test_levels_custom_multipliers(self):
        """Custom TP/SL multipliers must be supported."""
        levels = compute_trade_levels(current_price=1.1000, atr=0.0010, tp_mult=0.3, sl_mult=1.5)
        assert levels.tp == 1.1000 + 0.3 * 0.0010
        assert levels.sl == 1.1000 - 1.5 * 0.0010
        assert levels.tp_mult == 0.3
        assert levels.sl_mult == 1.5


# ============================================================================
# G. Multi-Symbol Tests
# ============================================================================

class TestMultiSymbol:
    """Verify inference across all 5 supported symbols."""

    @pytest.fixture(scope="session")
    def all_dfs(self):
        return {
            "EURUSD": make_daily_ohlcv("EURUSD", n_bars=200, price=1.1000, seed=42),
            "GBPUSD": make_daily_ohlcv("GBPUSD", n_bars=200, price=1.2500, seed=43),
            "AUDUSD": make_daily_ohlcv("AUDUSD", n_bars=200, price=0.6500, seed=44),
            "USDCHF": make_daily_ohlcv("USDCHF", n_bars=200, price=0.8800, seed=45),
            "XAUUSD": make_daily_ohlcv("XAUUSD", n_bars=200, price=2000.0, daily_vol=0.012, seed=42),
        }

    def test_all_symbols_supported(self):
        assert SUPPORTED_SYMBOLS == ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "XAUUSD"]

    def test_predict_all_returns_all_symbols(self, all_dfs):
        results = predict_all(all_dfs)
        assert set(results.keys()) == set(SUPPORTED_SYMBOLS)

    def test_each_symbol_gets_prediction(self, all_dfs):
        results = predict_all(all_dfs)
        for sym in SUPPORTED_SYMBOLS:
            pred = results[sym]
            assert isinstance(pred, RFBarrierPrediction)
            assert pred.symbol == sym
            assert pred.model_id == "FLUX-RF-BARRIER-v1.0"

    def test_symbols_have_probabilities(self, all_dfs):
        results = predict_all(all_dfs)
        for sym, pred in results.items():
            assert 0 <= pred.probability_barrier <= 1, (
                f"{sym}: invalid probability {pred.probability_barrier}"
            )

    def test_symbols_have_context(self, all_dfs):
        results = predict_all(all_dfs)
        for sym, pred in results.items():
            assert pred.ret1 is not None
            assert pred.ret5 is not None
            assert pred.sma50 is not None
            assert pred.current_price is not None
            assert pred.atr is not None


# ============================================================================
# H. Safety Tests
# ============================================================================

class TestSafety:
    """Verify the model fails closed on errors."""

    def test_missing_data_fails_closed(self):
        """None DataFrame must return a rejected prediction, not crash."""
        pred = predict_symbol("EURUSD", None)
        assert pred is not None
        assert pred.eligible is False

    def test_empty_dataframe_fails_closed(self):
        """Empty DataFrame must return a rejected prediction."""
        df = pd.DataFrame(columns=["open", "high", "low", "close"])
        pred = predict_symbol("EURUSD", df)
        assert pred is not None
        assert pred.eligible is False

    def test_insufficient_history_fails_closed(self):
        """DataFrame with < 55 bars must return rejected prediction."""
        df = make_daily_ohlcv(n_bars=30, price=1.1000, seed=42)
        pred = predict_symbol("EURUSD", df)
        assert pred is not None
        assert pred.eligible is False
        assert "insufficient" in pred.eligible_reason.lower()

    def test_nan_in_close_fails_closed(self):
        """DataFrame with NaN close must return rejected prediction."""
        df = make_daily_ohlcv(n_bars=60, price=1.1000, seed=42)
        df.iloc[-1, df.columns.get_loc("close")] = np.nan
        pred = predict_symbol("EURUSD", df)
        assert pred is not None
        assert pred.eligible is False
        assert "nan" in pred.eligible_reason.lower()

    def test_unsupported_symbol_fails_closed(self):
        """Unsupported symbol must return a rejected prediction, not crash."""
        df = make_daily_ohlcv("EURUSD", n_bars=60, price=1.1000, seed=42)
        pred = predict_symbol("NONEXISTENT", df)
        assert pred is not None
        assert pred.eligible is False
        assert "unsupported" in pred.eligible_reason.lower()

    def test_missing_model_for_symbol(self):
        """Symbol not in artifact must return rejected prediction."""
        # BTCUSD is not in the artifact (not in SUPPORTED_SYMBOLS)
        df = make_daily_ohlcv("BTCUSD", n_bars=60, price=50000.0, daily_vol=0.02, seed=42)
        pred = predict_symbol("BTCUSD", df)
        assert pred is not None
        assert pred.eligible is False
        assert "unsupported" in pred.eligible_reason.lower()

    def test_model_loading_failure_fails_closed(self, monkeypatch):
        """If model loading fails, prediction must be rejected."""
        # Monkeypatch _load_bundle to return False
        import app.models.rf_barrier as rf_mod
        original = rf_mod._bundle_loaded
        monkeypatch.setattr(rf_mod, "_bundle_loaded", False)
        monkeypatch.setattr(rf_mod, "_load_bundle", lambda: False)
        df = make_daily_ohlcv(n_bars=60, price=1.1000, seed=42)
        pred = predict_symbol("EURUSD", df)
        assert pred is not None
        assert pred.eligible is False
        assert "not_loaded" in pred.eligible_reason.lower()
        # Restore
        rf_mod._bundle_loaded = original

    def test_no_random_fallback(self, eurusd_df):
        """Prediction must use the real model, not random values."""
        pred = predict_symbol("EURUSD", eurusd_df)
        assert pred is not None
        # If eligible, probability must come from the real model
        if pred.eligible:
            assert pred.probability_barrier > 0.55
            # Verify it's not a round number (real model output)
            assert pred.probability_barrier != 0.5
            assert pred.probability_barrier != 0.75
            assert pred.probability_barrier != 1.0


# ============================================================================
# I. Model Metadata Tests
# ============================================================================

class TestModelMetadata:
    """Verify model identity and metadata."""

    def test_model_id(self):
        assert get_model_id() == "FLUX-RF-BARRIER-v1.0"

    def test_model_version(self):
        assert get_model_version() == "v1.0"

    def test_artifact_path(self):
        assert get_artifact_path() == RF_ARTIFACT_PATH
        assert get_artifact_path().name == "flux_rf_barrier_v1.0.joblib"

    def test_supported_symbols(self):
        assert get_supported_symbols() == SUPPORTED_SYMBOLS

    def test_is_champion(self):
        assert is_champion() is True

    def test_model_description(self):
        desc = get_model_description()
        assert "FLUX-RF-BARRIER-v1.0" in desc
        assert "RandomForestClassifier" in desc
        assert "ret1" in desc
        assert "ret5" in desc
        assert "0.55" in desc


# ============================================================================
# J. Prediction Output Test
# ============================================================================

class TestPredictionOutput:
    """Verify RFBarrierPrediction fields and dict serialization."""

    def test_prediction_to_dict(self, eurusd_df):
        pred = predict_symbol("EURUSD", eurusd_df)
        assert pred is not None
        d = pred.to_dict()
        expected_keys = {
            "model_id", "model_version", "symbol", "timestamp",
            "ret1", "ret5", "probability_barrier", "probability_fail",
            "sma50", "current_price", "atr", "trend_pass",
            "threshold", "eligible", "eligible_reason",
        }
        assert set(d.keys()) == expected_keys

    def test_prediction_dict_values(self, eurusd_df):
        pred = predict_symbol("EURUSD", eurusd_df)
        assert pred is not None
        d = pred.to_dict()
        assert d["model_id"] == "FLUX-RF-BARRIER-v1.0"
        assert d["model_version"] == "v1.0"
        assert d["symbol"] == "EURUSD"
        assert isinstance(d["timestamp"], str)
        assert isinstance(d["trend_pass"], bool)
        assert isinstance(d["eligible"], bool)
        assert d["threshold"] == 0.55


# ============================================================================
# K. Integration Tests
# ============================================================================

class TestIntegration:
    """End-to-end tests combining features, prediction, and trade levels."""

    def test_full_inference_chain(self, eurusd_df):
        """Full chain: features → prediction → trade levels (if eligible)."""
        pred = predict_symbol("EURUSD", eurusd_df)
        assert pred is not None
        if pred.eligible:
            levels = compute_trade_levels(
                current_price=pred.current_price,
                atr=pred.atr,
            )
            assert levels.entry == pred.current_price
            assert levels.tp > levels.entry
            assert levels.sl < levels.entry
            assert levels.r_value == pred.atr

    def test_full_chain_all_symbols(self):
        """Full chain across all 5 symbols."""
        dfs = {
            "EURUSD": make_daily_ohlcv("EURUSD", n_bars=200, price=1.1000, seed=42),
            "GBPUSD": make_daily_ohlcv("GBPUSD", n_bars=200, price=1.2500, seed=43),
            "AUDUSD": make_daily_ohlcv("AUDUSD", n_bars=200, price=0.6500, seed=44),
            "USDCHF": make_daily_ohlcv("USDCHF", n_bars=200, price=0.8800, seed=45),
            "XAUUSD": make_daily_ohlcv("XAUUSD", n_bars=200, price=2000.0, daily_vol=0.012, seed=42),
        }
        results = predict_all(dfs)
        for sym, pred in results.items():
            if pred.eligible:
                levels = compute_trade_levels(
                    current_price=pred.current_price,
                    atr=pred.atr,
                )
                assert levels.tp > levels.entry
                assert levels.sl < levels.entry

    def test_xauusd_inference(self, xauusd_df):
        """XAUUSD must produce valid inference."""
        pred = predict_symbol("XAUUSD", xauusd_df)
        assert pred is not None
        assert pred.symbol == "XAUUSD"
        assert 0 <= pred.probability_barrier <= 1
        assert pred.current_price > 0
        assert pred.atr > 0


# ============================================================================
# L. XGB Preservation Tests
# ============================================================================

class TestXGBPreservation:
    """Verify XGB model is preserved and not deleted."""

    def test_xgb_artifact_preserved(self):
        xgb_path = PROJECT_ROOT / "models" / "production" / "fx_regime_models.joblib"
        assert xgb_path.exists(), (
            f"XGB artifact must be preserved: {xgb_path}"
        )

    def test_xgb_not_deleted(self):
        """Verify XGB artifact still exists (we didn't delete it)."""
        xgb_path = PROJECT_ROOT / "models" / "production" / "fx_regime_models.joblib"
        assert xgb_path.stat().st_size > 1_000_000

    def test_rf_not_xgb(self, rf_bundle):
        """RF artifact must NOT be the XGB model."""
        # RF artifact path != XGB artifact path
        assert str(RF_ARTIFACT_PATH) != str(
            PROJECT_ROOT / "models" / "production" / "fx_regime_models.joblib"
        )
        # RF model type is RandomForestClassifier, not XGBRegressor
        for sym, model in rf_bundle["models"].items():
            from sklearn.ensemble import RandomForestClassifier
            assert isinstance(model, RandomForestClassifier)


# ============================================================================
# M. Historical Parity Test (deterministic fixture)
# ============================================================================

class TestHistoricalParity:
    """Verify the runtime reproduces the original model's decision contract.

    Uses deterministic fixture data to verify:
    - ret1, ret5 computation matches training code
    - SMA50 matches training code
    - ATR matches training code
    - predict_proba behavior matches training code
    """

    def test_ret1_matches_training_code(self):
        """ret1 = close.pct_change(1) — matches train_frozen_model.py."""
        df = make_daily_ohlcv(n_bars=60, price=1.1000, seed=42)
        ctx = build_features_and_context(df)
        # Recompute using the EXACT same method as training code
        expected_ret1 = df["close"].pct_change(1).iloc[-1]
        assert abs(ctx["ret1"] - expected_ret1) < 1e-12

    def test_ret5_matches_training_code(self):
        """ret5 = close.pct_change(5) — matches train_frozen_model.py."""
        df = make_daily_ohlcv(n_bars=60, price=1.1000, seed=42)
        ctx = build_features_and_context(df)
        expected_ret5 = df["close"].pct_change(5).iloc[-1]
        assert abs(ctx["ret5"] - expected_ret5) < 1e-12

    def test_atr_matches_training_code(self):
        """ATR computation must match build_barrier_target in training code."""
        df = make_daily_ohlcv(n_bars=60, price=1.1000, seed=42)
        high = df["high"]
        low = df["low"]
        close = df["close"]
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1)),
        ], axis=1).max(axis=1)
        atr_series = tr.rolling(14).mean().shift(1)
        expected_atr = atr_series.iloc[-1]
        ctx = build_features_and_context(df)
        assert ctx["valid"]
        assert abs(ctx["atr"] - expected_atr) < 1e-12, (
            f"ATR mismatch: {ctx['atr']} vs {expected_atr}"
        )

    def test_sma50_matches_config(self):
        """SMA50 must be simple moving average of last 50 closes."""
        df = make_daily_ohlcv(n_bars=60, price=1.1000, seed=42)
        ctx = build_features_and_context(df)
        expected_sma = df["close"].iloc[-50:].mean()
        assert abs(ctx["sma50"] - expected_sma) < 1e-12

    def test_trend_filter_matches_config(self):
        """Trend filter: close > SMA50 — matches frozen_model_config.json."""
        df = make_daily_ohlcv(n_bars=60, price=1.1000, daily_drift=0.002, seed=42)
        ctx = build_features_and_context(df)
        assert ctx["close"] > ctx["sma50"]
        assert ctx["trend_pass"] is True

    def test_prediction_matches_training_interface(self, rf_models, eurusd_df):
        """Inference must use the same interface as training code."""
        model = rf_models["EURUSD"]
        ctx = build_features_and_context(eurusd_df)
        # Training code does: rf.fit(train_df.iloc[:, :-1].values, ...)
        # Inference must use: model.predict_proba(X)
        X = ctx["features"]
        proba = model.predict_proba(X)
        assert proba.shape == (1, 2)
        # Training code uses: model.predict_proba(test_X)[0][1]
        # Our inference uses: model.predict_proba(X)[0][1]
        prob_barrier = model.predict_proba(X)[0][1]
        pred = predict_symbol("EURUSD", eurusd_df)
        assert abs(pred.probability_barrier - prob_barrier) < 1e-12


if __name__ == "__main__":
    pytest.main([__file__, "-q", "--tb=short", "-v"])
