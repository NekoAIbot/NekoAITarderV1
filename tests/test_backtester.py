"""Tests for Flux ID manager and backtester."""
import pytest
import json
from pathlib import Path
from unittest import mock
import numpy as np
import pandas as pd

from app.id_manager import IDManager


class TestIDManager:
    def test_sequential_ids(self, tmp_path, monkeypatch):
        monkeypatch.setattr("app.id_manager.ID_FILE", tmp_path / "id_state.json")
        mgr = IDManager()
        assert mgr.next() == 1
        assert mgr.next() == 2
        assert mgr.next() == 3

    def test_persistence(self, tmp_path, monkeypatch):
        monkeypatch.setattr("app.id_manager.ID_FILE", tmp_path / "id_state.json")
        mgr = IDManager()
        mgr.next()
        mgr.next()

        # Create new instance — should resume from saved state
        mgr2 = IDManager()
        assert mgr2.next() == 3

    def test_json_content(self, tmp_path, monkeypatch):
        monkeypatch.setattr("app.id_manager.ID_FILE", tmp_path / "id_state.json")
        mgr = IDManager()
        mgr.next()
        mgr.next()

        data = json.loads((tmp_path / "id_state.json").read_text())
        assert data["current_id"] == 2


class TestBacktester:
    def test_basic_backtest(self):
        from app.backtester import backtest_symbol

        # Create a simple model that always says BUY
        model = mock.MagicMock()
        model.lookback = 20
        model.predict.return_value = {"signal": "BUY", "confidence": 0.8}

        df = self._make_df(100)

        with mock.patch("app.backtester.fetch_market_data", return_value=df):
            with mock.patch("app.backtester.log_trade"):
                pl = backtest_symbol("EURUSD", model, fee_per_trade=0.0001)

        assert isinstance(pl, np.ndarray)

    def test_no_trades_when_hold(self):
        from app.backtester import backtest_symbol

        model = mock.MagicMock()
        model.lookback = 20
        model.predict.return_value = {"signal": "HOLD", "confidence": 0.0}

        df = self._make_df(100)

        with mock.patch("app.backtester.fetch_market_data", return_value=df):
            with mock.patch("app.backtester.log_trade"):
                pl = backtest_symbol("EURUSD", model)

        assert len(pl) == 0

    def test_fee_reduces_profit(self):
        """Verify that higher fees reduce total profit."""
        from app.backtester import backtest_symbol

        model = mock.MagicMock()
        model.lookback = 20
        # Always BUY
        model.predict.return_value = {"signal": "BUY", "confidence": 0.9}

        df = self._make_df(200)

        with mock.patch("app.backtester.fetch_market_data", return_value=df):
            with mock.patch("app.backtester.log_trade"):
                pl_no_fee = backtest_symbol("EURUSD", model, fee_per_trade=0.0)
                pl_with_fee = backtest_symbol("EURUSD", model, fee_per_trade=0.001)

        if len(pl_no_fee) > 0 and len(pl_with_fee) > 0:
            assert np.sum(pl_with_fee) < np.sum(pl_no_fee)

    def _make_df(self, n=100):
        np.random.seed(42)
        close = 1.1 + np.random.randn(n).cumsum() * 0.001
        return pd.DataFrame({
            "open": close + np.random.randn(n) * 0.0001,
            "high": close + abs(np.random.randn(n) * 0.001),
            "low": close - abs(np.random.randn(n) * 0.001),
            "close": close,
            "volume": np.random.randint(100, 1000, n),
        })
