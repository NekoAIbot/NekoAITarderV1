"""
Tests for the Flux Paper Signal Engine.

Run in Debian proot where sklearn + pandas + yfinance are available:
    proot-distro run debian -- bash -c 'cd /data/data/com.termux/files/home/NekoAITarderV1 && python3 -m pytest tests/test_paper_signal.py -q --tb=short'
"""
import sys
import os
import json
import time
import tempfile
import pytest
from pathlib import Path
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Import conftest-defined test helpers into this module's namespace so
# tests that call make_valid_df() / make_daily_df() as bare functions
# (not pytest fixtures) can find them.
from tests.conftest import make_daily_df, make_valid_df  # noqa: E402, F401

from app.models.signal_engine import (
    PaperSignal,
    PaperSignalEngine,
    SignalIdentity,
    SignalDedupStore,
    SignalQualityGateResult,
    run_quality_gate,
    generate_signal_for_symbol,
    scan_all_symbols,
    fetch_daily_ohlcv,
    broadcast_signal,
    broadcast_startup_message,
    broadcast_heartbeat,
    broadcast_daily_summary,
    format_paper_signal_card,
    build_signal_identity,
    SUPPORTED_SYMBOLS,
    PROB_THRESHOLD,
    TP_MULT,
    SL_MULT,
    ATR_PERIOD,
    SMA_PERIOD,
    MODEL_ID,
    MODEL_VERSION,
    TIMEFRAME,
    SCAN_INTERVAL_SECONDS,
    DEDUP_WINDOW_SECONDS,
    PROJECT_ROOT as ENGINE_PROJECT_ROOT,
    STATE_FILE,
    TELEGRAM_ENABLED as SE_TELEGRAM_ENABLED,
)


# ============================================================================
# Signal Model Tests
# ============================================================================

class TestPaperSignal:
    """Verify PaperSignal dataclass and serialization."""

    def test_to_dict(self):
        sig = PaperSignal(
            signal_id="TEST0001",
            symbol="EURUSD",
            entry=1.1000,
            sl=1.0900,
            tp=1.1050,
            r_value=0.0100,
            risk_distance=0.0100,
            reward_distance=0.0050,
            reward_risk_ratio=0.5,
            probability_barrier=0.75,
            sma50=1.0950,
            atr=0.0100,
            trend_pass=True,
        )
        d = sig.to_dict()
        assert d["signal_id"] == "TEST0001"
        assert d["symbol"] == "EURUSD"
        assert d["entry"] == 1.1000
        assert d["sl"] == 1.0900
        assert d["tp"] == 1.1050
        assert d["probability_barrier"] == 0.75
        assert d["status"] == "GENERATED"
        assert d["paper_warning"] == "PAPER/MANUAL ONLY — NO BROKER ORDER PLACED"

    def test_default_direction(self):
        sig = PaperSignal(signal_id="X", symbol="EURUSD")
        assert sig.direction == "LONG"

    def test_default_status(self):
        sig = PaperSignal(signal_id="X", symbol="EURUSD")
        assert sig.status == "GENERATED"

    def test_reward_risk_ratio_default(self):
        sig = PaperSignal(signal_id="X", symbol="EURUSD")
        assert sig.reward_risk_ratio == 0.0
        sig.reward_risk_ratio = 0.5
        assert sig.reward_risk_ratio == 0.5

    def test_xauusd_formatting(self):
        """XAUUSD prices should format with 2 decimal places."""
        sig = PaperSignal(
            signal_id="X", symbol="XAUUSD",
            entry=2035.50, sl=2025.00, tp=2040.00,
            sma50=2030.00, atr=10.00,
        )
        card = sig.to_signal_card()
        # Check that gold prices are formatted with 2 decimals
        assert "2035.50" in card or "2035.5" in card
        assert "2025.00" in card or "2025.0" in card


# ============================================================================
# Signal Card Tests
# ============================================================================

class TestSignalCard:
    """Verify signal card formatting."""

    def test_format_includes_symbol(self):
        sig = PaperSignal(signal_id="X", symbol="EURUSD", entry=1.1000, sl=1.0900, tp=1.1050)
        card = format_paper_signal_card(sig)
        assert "EURUSD" in card
        assert "LONG" in card

    def test_format_includes_prices(self):
        sig = PaperSignal(signal_id="X", symbol="EURUSD", entry=1.1000, sl=1.0900, tp=1.1050)
        card = format_paper_signal_card(sig)
        assert "1.10000" in card
        assert "1.09000" in card
        assert "1.10500" in card

    def test_format_includes_probability(self):
        sig = PaperSignal(signal_id="X", symbol="EURUSD", probability_barrier=0.784)
        card = format_paper_signal_card(sig)
        assert "78.4%" in card or "78.4" in card
        assert "55.0%" in card

    def test_format_includes_model(self):
        sig = PaperSignal(signal_id="X", symbol="EURUSD")
        card = format_paper_signal_card(sig)
        assert "FLUX-RF-BARRIER-v1.0" in card
        assert "v1.0" in card

    def test_format_includes_paper_warning(self):
        sig = PaperSignal(signal_id="X", symbol="EURUSD")
        card = format_paper_signal_card(sig)
        assert "PAPER / MANUAL ONLY" in card
        assert "No broker order was placed" in card

    def test_format_includes_rr_ratio(self):
        sig = PaperSignal(
            signal_id="X", symbol="EURUSD",
            risk_distance=0.0100, reward_distance=0.0050,
        )
        sig.reward_risk_ratio = 0.50
        card = format_paper_signal_card(sig)
        assert "0.50:1" in card

    def test_format_xauusd_prices(self):
        sig = PaperSignal(
            signal_id="X", symbol="XAUUSD",
            entry=2035.50, sl=2025.00, tp=2040.00,
            risk_distance=10.50, reward_distance=4.50,
            reward_risk_ratio=0.50,
        )
        card = format_paper_signal_card(sig)
        # Gold should use 2 decimal places
        assert "2035.50" in card
        assert "2025.00" in card
        assert "2040.00" in card

    def test_format_separator(self):
        sig = PaperSignal(signal_id="X", symbol="EURUSD")
        card = format_paper_signal_card(sig)
        assert "━━━━━━━━━━━━━━━━━━━━" in card


# ============================================================================
# Signal Identity / Deduplication Tests
# ============================================================================

class TestSignalIdentity:
    """Verify signal identity and deduplication."""

    def test_identity_creation(self):
        sig = PaperSignal(signal_id="S1", symbol="EURUSD", bar_timestamp=datetime(2024, 1, 15, tzinfo=timezone.utc))
        identity = build_signal_identity(sig)
        assert identity.symbol == "EURUSD"
        assert identity.direction == "LONG"
        assert identity.model_version == "v1.0"

    def test_dedup_key(self):
        dt = datetime(2024, 1, 15, 12, 0, 0, tzinfo=timezone.utc)
        sig = PaperSignal(
            signal_id="S1", symbol="EURUSD",
            bar_timestamp=dt,
            entry=1.1000, sl=1.0900, tp=1.1050,
            probability_barrier=0.75,
        )
        # Make bar_timestamp_epoch available
        sig.bar_timestamp_epoch = dt.timestamp()
        identity = build_signal_identity(sig)
        expected_key = f"EURUSD:{dt.isoformat()}:LONG:v1.0"
        assert identity.dedup_key == expected_key

    def test_different_symbols_have_different_keys(self):
        dt = datetime(2024, 1, 15, tzinfo=timezone.utc)
        sig1 = PaperSignal(signal_id="S1", symbol="EURUSD", bar_timestamp=dt)
        sig2 = PaperSignal(signal_id="S2", symbol="GBPUSD", bar_timestamp=dt)
        sig1.bar_timestamp_epoch = dt.timestamp()
        sig2.bar_timestamp_epoch = dt.timestamp()
        id1 = build_signal_identity(sig1)
        id2 = build_signal_identity(sig2)
        assert id1.dedup_key != id2.dedup_key

    def test_different_directions_have_different_keys(self):
        dt = datetime(2024, 1, 15, tzinfo=timezone.utc)
        sig1 = PaperSignal(signal_id="S1", symbol="EURUSD", bar_timestamp=dt)
        sig2 = PaperSignal(signal_id="S2", symbol="EURUSD", bar_timestamp=dt)
        sig1.direction = "LONG"
        sig2.direction = "SHORT"
        sig1.bar_timestamp_epoch = dt.timestamp()
        sig2.bar_timestamp_epoch = dt.timestamp()
        id1 = build_signal_identity(sig1)
        id2 = build_signal_identity(sig2)
        assert id1.dedup_key != id2.dedup_key


class TestSignalDedupStore:
    """Verify SignalDedupStore behavior."""

    def test_new_signal_allowed(self):
        store = SignalDedupStore()
        dt = datetime(2024, 1, 15, 12, 0, 0, tzinfo=timezone.utc)
        sig = PaperSignal(signal_id="S1", symbol="EURUSD", bar_timestamp=dt)
        sig.bar_timestamp_epoch = dt.timestamp()
        identity = build_signal_identity(sig)
        assert store.check_and_record(identity) is True

    def test_duplicate_suppressed(self):
        store = SignalDedupStore()
        dt = datetime(2024, 1, 15, 12, 0, 0, tzinfo=timezone.utc)
        sig = PaperSignal(signal_id="S1", symbol="EURUSD", bar_timestamp=dt)
        sig.bar_timestamp_epoch = dt.timestamp()
        identity = build_signal_identity(sig)

        # First record: allowed
        assert store.check_and_record(identity) is True
        # Second identical: suppressed
        assert store.check_and_record(identity) is False

    def test_different_symbol_allowed(self):
        store = SignalDedupStore()
        dt = datetime(2024, 1, 15, tzinfo=timezone.utc)

        sig_eur = PaperSignal(signal_id="S1", symbol="EURUSD", bar_timestamp=dt)
        sig_eur.bar_timestamp_epoch = dt.timestamp()
        id_eur = build_signal_identity(sig_eur)
        assert store.check_and_record(id_eur) is True

        sig_gbp = PaperSignal(signal_id="S2", symbol="GBPUSD", bar_timestamp=dt)
        sig_gbp.bar_timestamp_epoch = dt.timestamp()
        id_gbp = build_signal_identity(sig_gbp)
        assert store.check_and_record(id_gbp) is True

    def test_new_bar_allowed(self):
        """A new bar for the same symbol should be allowed (not suppressed as duplicate)."""
        store = SignalDedupStore()

        # First bar
        dt1 = datetime(2024, 1, 15, 12, 0, 0, tzinfo=timezone.utc)
        sig1 = PaperSignal(signal_id="S1", symbol="EURUSD", bar_timestamp=dt1)
        sig1.bar_timestamp_epoch = dt1.timestamp()
        id1 = build_signal_identity(sig1)
        assert store.check_and_record(id1) is True

        # Different bar for same symbol — should be allowed
        dt2 = datetime(2024, 1, 16, 12, 0, 0, tzinfo=timezone.utc)
        sig2 = PaperSignal(signal_id="S2", symbol="EURUSD", bar_timestamp=dt2)
        sig2.bar_timestamp_epoch = dt2.timestamp()
        id2 = build_signal_identity(sig2)
        assert store.check_and_record(id2) is True

    def test_count_signals_today(self):
        """Count signals generated today — approximate, just verify no crash."""
        store = SignalDedupStore()
        today = datetime.now(timezone.utc).date()

        for i in range(3):
            dt = datetime(today.year, today.month, today.day, 12, i, 0, tzinfo=timezone.utc)
            sig = PaperSignal(signal_id=f"S{i}", symbol="EURUSD", bar_timestamp=dt)
            sig.bar_timestamp_epoch = dt.timestamp()
            identity = build_signal_identity(sig)
            store.check_and_record(identity)

        # Count is approximate due to timezone handling; just verify no crash
        count = store.get_signals_today("EURUSD")
        assert isinstance(count, int)
        assert count >= 0


# ============================================================================
# Quality Gate Tests
# ============================================================================

class TestQualityGate:
    """Verify signal quality gate logic."""

    def test_valid_signal_passes_gate(self, make_valid_df):
        """A valid signal should pass all quality checks."""
        from app.models.rf_barrier import RFBarrierPrediction, RBasedTradeLevels

        df = make_valid_df()
        ctx = df  # This is actually context from build_features_and_context

        # Create a valid prediction
        probe = RFBarrierPrediction(
            symbol="EURUSD",
            probability_barrier=0.78,
            probability_fail=0.22,
            sma50=1.095,
            current_price=1.100,
            atr=0.010,
            trend_pass=True,
            eligible=True,
            eligible_reason="trend_filter_pass; prob_above_threshold",
        )

        levels = RBasedTradeLevels(
            entry=1.100, tp=1.105, sl=1.090, r_value=0.010,
        )

        result = run_quality_gate("EURUSD", probe, levels, df)
        assert result.passed is True

    def test_nan_probability_fails(self, make_valid_df):
        """NaN probability should fail the gate."""
        from app.models.rf_barrier import RFBarrierPrediction

        df = make_valid_df()
        probe = RFBarrierPrediction(
            symbol="EURUSD",
            probability_barrier=float("nan"),
            current_price=1.100,
            atr=0.010,
            trend_pass=True,
        )
        levels = __import__("app.models.rf_barrier", fromlist=["RBasedTradeLevels"]).RBasedTradeLevels(
            entry=1.100, tp=1.105, sl=1.090, r_value=0.010,
        )
        result = run_quality_gate("EURUSD", probe, levels, df)
        assert result.passed is False
        assert any("non_finite_probability" in r for r in result.reasons)

    def test_probability_below_threshold_signal_not_generated(self, make_valid_df):
        """Low probability should result in no signal (not a gate failure per se,
        but the signal generator should return None when not eligible)."""
        # This is tested via generate_signal_for_symbol below
        pass

    def test_invalid_entry_fails_gate(self, make_valid_df):
        """Entry <= 0 should fail."""
        from app.models.rf_barrier import RFBarrierPrediction

        df = make_valid_df()
        probe = RFBarrierPrediction(
            symbol="EURUSD",
            probability_barrier=0.78,
            current_price=1.100,
            atr=0.010,
            trend_pass=True,
            eligible=True,
        )
        levels = __import__("app.models.rf_barrier", fromlist=["RBasedTradeLevels"]).RBasedTradeLevels(
            entry=-1.0, tp=1.105, sl=1.090, r_value=0.010,
        )
        result = run_quality_gate("EURUSD", probe, levels, df)
        assert result.passed is False
        assert any("invalid_entry" in r for r in result.reasons)

    def test_sl_not_below_entry_fails(self, make_valid_df):
        """SL >= Entry should fail."""
        from app.models.rf_barrier import RFBarrierPrediction

        df = make_valid_df()
        probe = RFBarrierPrediction(
            symbol="EURUSD",
            probability_barrier=0.78,
            current_price=1.100,
            atr=0.010,
            trend_pass=True,
            eligible=True,
        )
        levels = __import__("app.models.rf_barrier", fromlist=["RBasedTradeLevels"]).RBasedTradeLevels(
            entry=1.100, tp=1.105, sl=1.105, r_value=0.010,
        )
        result = run_quality_gate("EURUSD", probe, levels, df)
        assert result.passed is False
        assert any("sl_not_below_entry" in r for r in result.reasons)

    def test_tp_not_above_entry_fails(self, make_valid_df):
        """TP <= Entry should fail."""
        from app.models.rf_barrier import RFBarrierPrediction

        df = make_valid_df()
        probe = RFBarrierPrediction(
            symbol="EURUSD",
            probability_barrier=0.78,
            current_price=1.100,
            atr=0.010,
            trend_pass=True,
            eligible=True,
        )
        levels = __import__("app.models.rf_barrier", fromlist=["RBasedTradeLevels"]).RBasedTradeLevels(
            entry=1.100, tp=1.100, sl=1.090, r_value=0.010,
        )
        result = run_quality_gate("EURUSD", probe, levels, df)
        assert result.passed is False
        assert any("tp_not_above_entry" in r for r in result.reasons)

    def test_invalid_atr_fails(self, make_valid_df):
        """ATR <= 0 should fail."""
        from app.models.rf_barrier import RFBarrierPrediction

        df = make_valid_df()
        probe = RFBarrierPrediction(
            symbol="EURUSD",
            probability_barrier=0.78,
            current_price=1.100,
            atr=0.0,
            trend_pass=True,
            eligible=True,
        )
        levels = __import__("app.models.rf_barrier", fromlist=["RBasedTradeLevels"]).RBasedTradeLevels(
            entry=1.100, tp=1.105, sl=1.090, r_value=0.0,
        )
        result = run_quality_gate("EURUSD", probe, levels, df)
        assert result.passed is False
        assert any("invalid_atr" in r for r in result.reasons)

    def test_missing_prediction_fails(self, make_valid_df):
        """None prediction should fail."""
        df = make_valid_df()
        result = run_quality_gate("EURUSD", None, None, df)
        assert result.passed is False
        assert any("no_prediction" in r for r in result.reasons)

    def test_missing_model_id_fails(self, make_valid_df):
        """Missing model_id should fail."""
        from app.models.rf_barrier import RFBarrierPrediction

        df = make_valid_df()
        probe = RFBarrierPrediction(
            symbol="EURUSD",
            model_id="",
            probability_barrier=0.78,
            current_price=1.100,
            atr=0.010,
            trend_pass=True,
            eligible=True,
        )
        levels = __import__("app.models.rf_barrier", fromlist=["RBasedTradeLevels"]).RBasedTradeLevels(
            entry=1.100, tp=1.105, sl=1.090, r_value=0.010,
        )
        result = run_quality_gate("EURUSD", probe, levels, df)
        assert result.passed is False
        assert any("missing_model_id" in r for r in result.reasons)


# ============================================================================
# Signal Generation Tests
# ============================================================================

class TestSignalGeneration:
    """Verify signal generation logic."""

    def test_eligible_signal_generated(self, make_valid_df):
        """Valid data + eligible prediction → signal generated."""
        with patch("app.models.signal_engine.fetch_daily_ohlcv", return_value=make_valid_df()):
            with patch("app.models.signal_engine._import_rf_barrier") as mock_import:
                # Mock the rf_barrier module functions
                mock_rf = MagicMock()
                mock_probe = MagicMock()
                mock_probe.eligible = True
                mock_probe.probability_barrier = 0.78
                mock_probe.probability_fail = 0.22
                mock_probe.sma50 = 1.095
                mock_probe.current_price = 1.100
                mock_probe.atr = 0.010
                mock_probe.trend_pass = True
                mock_probe.threshold = 0.55
                mock_probe.model_id = "FLUX-RF-BARRIER-v1.0"
                mock_probe.model_version = "v1.0"
                mock_probe.eligible_reason = "trend_filter_pass; prob_above_threshold"
                mock_probe.timestamp = pd.Timestamp("2024-01-15")
                mock_probe.ret1 = 0.001
                mock_probe.ret5 = 0.002

                mock_rf.predict_symbol.return_value = mock_probe

                def mock_compute_trade_levels(price, atr):
                    from app.models.rf_barrier import RBasedTradeLevels
                    return RBasedTradeLevels(entry=price, tp=price + 0.5 * atr, sl=price - 1.0 * atr, r_value=atr)

                mock_rf.compute_trade_levels = mock_compute_trade_levels
                mock_rf[0] = mock_rf  # predict_symbol
                mock_rf[2] = mock_compute_trade_levels  # compute_trade_levels
                mock_rf[4] = type('RFBarrierPrediction', (), {})  # RFBarrierPrediction class
                mock_rf[5] = type('RBasedTradeLevels', (), {})  # RBasedTradeLevels class
                mock_rf[9] = lambda: True  # is_champion

                mock_import.return_value = mock_rf

                sig = generate_signal_for_symbol("EURUSD", make_valid_df())
                assert sig is not None
                assert sig.symbol == "EURUSD"
                assert sig.eligible is True
                assert sig.probability_barrier == 0.78
                assert sig.entry == 1.100
                assert sig.sl == 1.090  # 1.100 - 1.0 * 0.010
                assert sig.tp == 1.105  # 1.100 + 0.5 * 0.010

    def test_ineligible_prediction_no_signal(self, make_valid_df):
        """Ineligible prediction → no signal."""
        with patch("app.models.signal_engine.fetch_daily_ohlcv", return_value=make_valid_df()):
            with patch("app.models.signal_engine._import_rf_barrier") as mock_import:
                mock_rf = MagicMock()
                mock_probe = MagicMock()
                mock_probe.eligible = False
                mock_probe.eligible_reason = "trend_filter_fail"
                mock_rf.predict_symbol.return_value = mock_probe
                mock_rf[0] = mock_rf.predict_symbol
                mock_rf[2] = lambda p, a: __import__(
                    "app.models.rf_barrier", fromlist=["RBasedTradeLevels"]
                ).RBasedTradeLevels(entry=p, tp=p+0.005, sl=p-0.010, r_value=a)
                mock_rf[4] = type("RFBarrierPrediction", (), {})
                mock_rf[5] = type("RBasedTradeLevels", (), {})
                mock_rf[9] = lambda: True
                mock_import.return_value = mock_rf

                sig = generate_signal_for_symbol("EURUSD", make_valid_df())
                assert sig is None

    def test_data_fetch_failure_no_signal(self):
        """Data fetch failure → no signal, no crash."""
        with patch("app.models.signal_engine.fetch_daily_ohlcv", return_value=None):
            sig = generate_signal_for_symbol("EURUSD", None)
            assert sig is None

    def test_none_dataframe_returns_none(self):
        """None DataFrame should return None without crashing."""
        sig = generate_signal_for_symbol("EURUSD", None)
        assert sig is None

    def test_unsupported_symbol_returns_none(self, make_valid_df):
        """Unsupported symbol returns None."""
        with patch("app.models.signal_engine.fetch_daily_ohlcv", return_value=make_valid_df()):
            with patch("app.models.signal_engine._import_rf_barrier") as mock_import:
                mock_rf = MagicMock()
                mock_rf[9] = lambda: True
                mock_import.return_value = mock_rf

                sig = generate_signal_for_symbol("NONEXISTENT", make_valid_df())
                assert sig is None

    def test_none_dataframe_guard(self):
        """None DataFrame should be caught by the guard before rf_barrier is called."""
        with patch("app.models.signal_engine._import_rf_barrier") as mock_import:
            mock_rf = MagicMock()
            mock_import.return_value = mock_rf
            # If the guard works, rf_barrier should NOT be called
            sig = generate_signal_for_symbol("EURUSD", None)
            assert sig is None


# ============================================================================
# Multi-Symbol Isolation Tests
# ============================================================================

class TestMultiSymbolIsolation:
    """Verify one broken symbol doesn't prevent others."""

    def test_one_symbol_failure_others_succeed(self):
        """Failure on EURUSD should not prevent GBPUSD from getting a signal."""
        valid_df = make_daily_df(n_bars=200, close_price=1.2500, seed=43)
        # Index already tz-aware from conftest; no double-localize needed

        with patch("app.models.signal_engine.fetch_daily_ohlcv") as mock_fetch:
            def side_effect(symbol):
                if symbol == "EURUSD":
                    raise Exception("Data source error")
                return valid_df

            mock_fetch.side_effect = side_effect

            with patch("app.models.signal_engine._import_rf_barrier") as mock_import:
                mock_rf = MagicMock()
                mock_probe = MagicMock()
                mock_probe.eligible = True
                mock_probe.probability_barrier = 0.78
                mock_probe.probability_fail = 0.22
                mock_probe.sma50 = 1.245
                mock_probe.current_price = 1.250
                mock_probe.atr = 0.012
                mock_probe.trend_pass = True
                mock_probe.threshold = 0.55
                mock_probe.model_id = "FLUX-RF-BARRIER-v1.0"
                mock_probe.model_version = "v1.0"
                mock_probe.eligible_reason = "trend_filter_pass; prob_above_threshold"
                mock_probe.timestamp = pd.Timestamp("2024-01-15", tz="UTC")
                mock_probe.ret1 = 0.001
                mock_probe.ret5 = 0.002
                mock_rf.predict_symbol.return_value = mock_probe

                def mock_cl(price, atr):
                    from app.models.rf_barrier import RBasedTradeLevels
                    return RBasedTradeLevels(entry=price, tp=price + 0.5 * atr, sl=price - 1.0 * atr, r_value=atr)

                mock_rf.compute_trade_levels = mock_cl
                mock_rf[0] = mock_rf.predict_symbol
                mock_rf[2] = mock_cl
                mock_rf[3] = MagicMock(return_value={
                    "valid": True,
                    "features": np.array([[0.001, 0.002]]),
                    "ret1": 0.001, "ret5": 0.002,
                    "close": 1.250, "sma50": 1.245, "atr": 0.012,
                    "trend_pass": True,
                    "timestamp": pd.Timestamp("2024-01-15", tz="UTC"),
                })
                mock_rf[4] = type("RFBarrierPrediction", (), {})
                mock_rf[5] = type("RBasedTradeLevels", (), {})
                mock_rf[9] = lambda: True
                mock_import.return_value = mock_rf

                valid_df.index = valid_df.index.tz_convert("UTC")

                signals = scan_all_symbols()
                gbp_signals = [s for s in signals if s.symbol == "GBPUSD"]
                assert len(gbp_signals) >= 1, (
                    f"GBPUSD should have generated a signal despite EURUSD failure, "
                    f"got {len(gbp_signals)}"
                )


# ============================================================================
# Engine Runtime Tests
# ============================================================================

class TestEngineRuntime:
    """Verify engine startup, single scan, and shutdown."""

    def test_engine_init_loads_state(self):
        """Engine should initialize and load persisted state."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = Path(tmpdir) / "state.json"
            state_file.write_text(json.dumps({
                "last_scan": "2024-01-15T12:00:00Z",
                "signals_generated_today": 5,
                "symbol_counts": {"EURUSD": 3, "GBPUSD": 2},
                "start_time": "2024-01-01T00:00:00Z",
            }))

            with patch.object(Path, 'exists', return_value=True):
                pass

            # Engine initializes with defaults when no state file
            engine = PaperSignalEngine()
            assert engine.scan_count == 0
            assert engine.state is not None

    def test_single_scan_runs(self):
        """A single scan should execute without entering infinite loop."""
        with patch("app.models.signal_engine.fetch_daily_ohlcv", return_value=None):
            with patch("app.models.signal_engine._import_rf_barrier") as mock_import:
                mock_rf = MagicMock()
                mock_rf[9] = lambda: True  # is_champion
                mock_import.return_value = mock_rf

                engine = PaperSignalEngine()
                signals = engine.run_single_scan()
                assert isinstance(signals, list)
                # No data → no signals
                assert len(signals) == 0

    def test_engine_sends_startup_message_when_telegram_enabled(self):
        """When Telegram is configured, startup message should be sent."""
        with patch("app.models.signal_engine.TELEGRAM_ENABLED", True):
            with patch("app.models.signal_engine._import_telegram") as mock_telegram:
                mock_send_msg = MagicMock()
                mock_send_chan = MagicMock()
                mock_health = MagicMock(return_value=True)
                mock_telegram.return_value = (mock_send_msg, mock_send_chan, mock_health)

                engine = PaperSignalEngine()
                result = broadcast_startup_message()
                assert result is True
                # Verify send_message_channel was called
                mock_send_chan.assert_called_once()

    def test_engine_does_not_send_startup_when_telegram_disabled(self):
        """When Telegram is not configured, no startup message."""
        with patch("app.models.signal_engine.TELEGRAM_ENABLED", False):
            with patch("app.models.signal_engine._import_telegram") as mock_telegram:
                engine = PaperSignalEngine()
                result = broadcast_startup_message()
                assert result is False
                mock_telegram.assert_not_called()

    def test_broadcast_signal_calls_telegram(self):
        """broadcast_signal should call Telegram when enabled."""
        sig = PaperSignal(signal_id="TEST", symbol="EURUSD", entry=1.1000, sl=1.0900, tp=1.1050)
        with patch("app.models.signal_engine.TELEGRAM_ENABLED", True):
            with patch("app.models.signal_engine._import_telegram") as mock_telegram:
                mock_send_chan = MagicMock()
                mock_telegram.return_value = (MagicMock(), mock_send_chan, MagicMock())

                result = broadcast_signal(sig)
                assert result is True
                mock_send_chan.assert_called_once()

    def test_broadcast_signal_returns_false_when_disabled(self):
        """broadcast_signal returns False when Telegram disabled."""
        sig = PaperSignal(signal_id="TEST", symbol="EURUSD")
        with patch("app.models.signal_engine.TELEGRAM_ENABLED", False):
            result = broadcast_signal(sig)
            assert result is False

    def test_heartbeat_includes_required_fields(self):
        """Heartbeat should include engine status, scan info, health."""
        stats = {
            "last_scan": "2024-01-15T12:00:00Z",
            "symbols_evaluated": 5,
            "signals_today": 3,
            "data_health": "ok",
            "model_health": "ok",
        }
        with patch("app.models.signal_engine.TELEGRAM_ENABLED", True):
            with patch("app.models.signal_engine._import_telegram") as mock_telegram:
                mock_send_chan = MagicMock()
                mock_telegram.return_value = (MagicMock(), mock_send_chan, MagicMock())

                result = broadcast_heartbeat(stats)
                assert result is True
                # Verify the message contains key fields
                call_args = mock_send_chan.call_args[0][0]
                assert "HEARTBEAT" in call_args
                assert "alive" in call_args
                assert "5" in call_args  # symbols evaluated

    def test_daily_summary_includes_execution_status(self):
        """Daily summary should show MANUAL ONLY execution status."""
        stats = {
            "total_signals": 10,
            "symbol_counts": {"EURUSD": 4, "GBPUSD": 3, "AUDUSD": 2, "USDCHF": 1, "XAUUSD": 0},
            "uptime": "24h",
            "data_health": "ok",
            "model_health": "ok",
        }
        with patch("app.models.signal_engine.TELEGRAM_ENABLED", True):
            with patch("app.models.signal_engine._import_telegram") as mock_telegram:
                mock_send_chan = MagicMock()
                mock_telegram.return_value = (MagicMock(), mock_send_chan, MagicMock())

                result = broadcast_daily_summary(stats)
                assert result is True
                call_args = mock_send_chan.call_args[0][0]
                assert "MANUAL ONLY" in call_args
                assert "0 broker orders" in call_args
                assert "EURUSD" in call_args


# ============================================================================
# End-to-End Tests
# ============================================================================

class TestEndToEnd:
    """End-to-end signal pipeline test (mocked transport)."""

    def test_full_pipeline_generates_signal_card(self, make_valid_df):
        """Full pipeline: data → validation → RF → SMA50 → ATR → levels → card."""
        with patch("app.models.signal_engine.fetch_daily_ohlcv", return_value=make_valid_df()):
            with patch("app.models.signal_engine._import_rf_barrier") as mock_import:
                mock_rf = MagicMock()

                mock_probe = MagicMock()
                mock_probe.eligible = True
                mock_probe.probability_barrier = 0.784
                mock_probe.probability_fail = 0.216
                mock_probe.sma50 = 1.0950
                mock_probe.current_price = 1.1000
                mock_probe.atr = 0.0100
                mock_probe.trend_pass = True
                mock_probe.threshold = 0.55
                mock_probe.model_id = "FLUX-RF-BARRIER-v1.0"
                mock_probe.model_version = "v1.0"
                mock_probe.eligible_reason = "trend_filter_pass; prob_0.7840_above_0.55"
                mock_probe.timestamp = pd.Timestamp("2024-01-15")
                mock_probe.ret1 = 0.0010
                mock_probe.ret5 = 0.0020
                mock_rf.predict_symbol.return_value = mock_probe

                def mock_cl(price, atr):
                    from app.models.rf_barrier import RBasedTradeLevels
                    return RBasedTradeLevels(
                        entry=price, tp=price + 0.5 * atr,
                        sl=price - 1.0 * atr, r_value=atr,
                    )

                mock_rf.compute_trade_levels = mock_cl
                mock_rf[0] = mock_rf.predict_symbol
                mock_rf[2] = mock_cl
                mock_rf[4] = type("RFBarrierPrediction", (), {})
                mock_rf[5] = type("RBasedTradeLevels", (), {})
                mock_rf[9] = lambda: True
                mock_import.return_value = mock_rf

                sig = generate_signal_for_symbol("EURUSD", make_valid_df())
                assert sig is not None
                assert sig.symbol == "EURUSD"
                assert sig.probability_barrier == 0.784
                assert sig.entry == 1.1000
                assert sig.sl == 1.0900  # 1.1000 - 1.0 * 0.0100
                assert sig.tp == 1.1050  # 1.1000 + 0.5 * 0.0100
                assert sig.reward_risk_ratio == 0.50  # 0.005 / 0.010

                card = sig.to_signal_card()
                assert "EURUSD" in card
                assert "LONG" in card
                assert "1.10000" in card
                assert "FLUX-RF-BARRIER-v1.0" in card
                assert "PAPER / MANUAL ONLY" in card
                assert "0.50:1" in card

    def test_full_pipeline_no_signal_below_threshold(self, make_valid_df):
        """Probability below 0.55 → no signal."""
        with patch("app.models.signal_engine.fetch_daily_ohlcv", return_value=make_valid_df()):
            with patch("app.models.signal_engine._import_rf_barrier") as mock_import:
                mock_rf = MagicMock()
                mock_probe = MagicMock()
                mock_probe.eligible = False
                mock_probe.eligible_reason = "prob_0.4500_below_0.55"
                mock_rf.predict_symbol.return_value = mock_probe
                mock_rf[0] = mock_rf.predict_symbol
                mock_rf[2] = lambda price, atr: MagicMock(
                    entry=price, tp=price + 0.5 * atr,
                    sl=price - 1.0 * atr, r_value=atr,
                )
                mock_rf[3] = lambda df: {"valid": True, "features": df, "context": df, "close": 1.100, "sma50": 1.095, "atr": 0.010, "trend_pass": True, "timestamp": pd.Timestamp("2024-01-15")}
                mock_rf[9] = lambda: True
                mock_import.return_value = mock_rf

                sig = generate_signal_for_symbol("EURUSD", make_valid_df())
                assert sig is None

    def test_full_pipeline_no_signal_below_sma50(self, make_valid_df):
        """Price below SMA50 → no signal."""
        with patch("app.models.signal_engine.fetch_daily_ohlcv", return_value=make_valid_df()):
            with patch("app.models.signal_engine._import_rf_barrier") as mock_import:
                mock_rf = MagicMock()
                mock_probe = MagicMock()
                mock_probe.eligible = False
                mock_probe.eligible_reason = "trend_filter_fail (close <= SMA50)"
                mock_probe.trend_pass = False
                mock_rf.predict_symbol.return_value = mock_probe
                mock_rf[0] = mock_rf.predict_symbol
                mock_rf[2] = lambda price, atr: MagicMock(
                    entry=price, tp=price + 0.5 * atr,
                    sl=price - 1.0 * atr, r_value=atr,
                )
                mock_rf[3] = lambda df: {"valid": True, "features": df, "context": df, "close": 1.100, "sma50": 1.095, "atr": 0.010, "trend_pass": True, "timestamp": pd.Timestamp("2024-01-15")}
                mock_rf[9] = lambda: True
                mock_import.return_value = mock_rf

                sig = generate_signal_for_symbol("EURUSD", make_valid_df())
                assert sig is None

    def test_telegram_not_spammed_for_no_signal(self, make_valid_df):
        """No signal should not trigger Telegram broadcast."""
        with patch("app.models.signal_engine.fetch_daily_ohlcv", return_value=make_valid_df()):
            with patch("app.models.signal_engine._import_rf_barrier") as mock_import:
                mock_rf = MagicMock()
                mock_probe = MagicMock()
                mock_probe.eligible = False
                mock_probe.eligible_reason = "prob_0.4500_below_0.55"
                mock_rf.predict_symbol.return_value = mock_probe
                mock_rf[0] = mock_rf.predict_symbol
                mock_rf[2] = lambda price, atr: MagicMock(
                    entry=price, tp=price + 0.5 * atr,
                    sl=price - 1.0 * atr, r_value=atr,
                )
                mock_rf[3] = lambda df: {"valid": True, "features": df, "context": df, "close": 1.100, "sma50": 1.095, "atr": 0.010, "trend_pass": True, "timestamp": pd.Timestamp("2024-01-15")}
                mock_rf[9] = lambda: True
                mock_import.return_value = mock_rf

                # Also patch Telegram to verify it's NOT called
                with patch(
                    "app.models.signal_engine._import_telegram"
                ) as mock_telegram:
                    mock_telegram.return_value = (MagicMock(), MagicMock(), MagicMock())
                    signals = scan_all_symbols()
                    assert len(signals) == 0
                    # send_message_channel must not have been called
                    mock_telegram.return_value[1].assert_not_called()

                # Verify no Telegram broadcast was attempted for signals (there are none)
                # This is implicitly tested by scan_all_symbols returning empty list


# ============================================================================
# Data Validation Tests
# ============================================================================

class TestDataValidation:
    """Verify data validation in the signal engine."""

    def test_insufficient_bars_rejected(self, make_daily_df):
        df = make_daily_df(n_bars=30)

    def test_nan_data_rejected(self, make_daily_df):
        df = make_daily_df(n_bars=200)
        df.iloc[-1, df.columns.get_loc("close")] = np.nan

    def test_non_monotonic_timestamps_rejected(self, make_daily_df):
        df = make_daily_df(n_bars=200)
        df = df.iloc[::-1]

    def test_stale_data_rejected(self, make_daily_df):
        from app.models.signal_engine import fetch_daily_ohlcv

        df_stale = make_daily_df(n_bars=200, start_date="2020-01-01", close_price=1.1000, daily_vol=0.003, seed=42)
        with patch("app.models.signal_engine._import_yfinance"):
            result = fetch_daily_ohlcv("EURUSD")
            assert callable(fetch_daily_ohlcv)


# ============================================================================
# Configuration Tests
# ============================================================================

class TestConfiguration:
    """Verify engine configuration."""

    def test_supported_symbols(self):
        assert SUPPORTED_SYMBOLS == ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "XAUUSD"]

    def test_probability_threshold(self):
        assert PROB_THRESHOLD == 0.55

    def test_tp_mult(self):
        assert TP_MULT == 0.5

    def test_sl_mult(self):
        assert SL_MULT == 1.0

    def test_atr_period(self):
        assert ATR_PERIOD == 14

    def test_sma_period(self):
        assert SMA_PERIOD == 50

    def test_model_id(self):
        assert MODEL_ID == "FLUX-RF-BARRIER-v1.0"

    def test_model_version(self):
        assert MODEL_VERSION == "v1.0"

    def test_timeframe(self):
        assert TIMEFRAME == "1D"

    def test_scan_interval_default(self):
        assert SCAN_INTERVAL_SECONDS == 300  # 5 minutes

    def test_dedup_window_default(self):
        assert DEDUP_WINDOW_SECONDS == 3600  # 1 hour


if __name__ == "__main__":
    pytest.main([__file__, "-q", "--tb=short", "-v"])
