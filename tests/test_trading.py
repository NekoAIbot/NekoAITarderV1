"""Tests for Flux trading engine."""
import pathlib
import sys
from unittest import mock

import pytest
import pandas as pd
import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent

# Mock heavy ML modules BEFORE importing trading.py to avoid slow imports
_mock_sklearn = mock.MagicMock()
_mock_xgboost = mock.MagicMock()
_mock_joblib = mock.MagicMock()
_mock_tf = mock.MagicMock()

# Save originals (if any) so we don't pollute other tests
_originals = {}
for mod_name in ['sklearn', 'xgboost', 'joblib', 'tensorflow']:
    if mod_name in sys.modules:
        _originals[mod_name] = sys.modules[mod_name]

sys.modules['sklearn'] = _mock_sklearn
sys.modules['sklearn.preprocessing'] = mock.MagicMock()
sys.modules['sklearn.pipeline'] = mock.MagicMock()
sys.modules['sklearn.ensemble'] = mock.MagicMock()
sys.modules['xgboost'] = _mock_xgboost
sys.modules['joblib'] = _mock_joblib
sys.modules['tensorflow'] = _mock_tf
sys.modules['tensorflow.keras'] = mock.MagicMock()
sys.modules['tensorflow.keras.models'] = mock.MagicMock()
sys.modules['tensorflow.keras.layers'] = mock.MagicMock()
sys.modules['tensorflow.keras.callbacks'] = mock.MagicMock()


def _make_df(n=600):
    """Create a realistic DataFrame for testing."""
    np.random.seed(42)
    close = 1.1 + np.random.randn(n).cumsum() * 0.001
    return pd.DataFrame({
        "open": close + np.random.randn(n) * 0.0001,
        "high": close + abs(np.random.randn(n) * 0.001),
        "low": close - abs(np.random.randn(n) * 0.001),
        "close": close,
        "volume": np.random.randint(100, 1000, n),
    })


def test_no_unconditional_auto_close_or_fabricated_pnl():
    """Verify no unconditional close or fabricated P&L in trading.py."""
    path = PROJECT_ROOT / "app" / "trading.py"
    source = path.read_text(encoding="utf-8")
    assert "close_trade(mt5, ticket, sym)" not in source
    assert "random.choice([TP_AMOUNT * pip, -SL_AMOUNT * pip])" not in source


def test_executed_trade_logs_pending_close():
    """Verify a trade goes through to executed_pending_close status."""
    from app import trading

    calls = []

    # Stub out side effects
    with mock.patch.object(trading, "send_message"), \
         mock.patch.object(trading, "send_message_channel"), \
         mock.patch.object(trading, "fetch_market_data", return_value=_make_df()), \
         mock.patch.object(trading, "get_news_sentiment", return_value=0.0), \
         mock.patch.object(trading, "log_trade_event", side_effect=lambda **kw: calls.append(kw)), \
         mock.patch.object(trading, "initialize_mt5", return_value=False), \
         mock.patch.object(trading, "open_trade", return_value=type("R", (), {"retcode": 0, "order": 12345})()), \
         mock.patch.object(trading, "close_trade"), \
         mock.patch.object(trading, "shutdown_mt5"), \
         mock.patch.object(trading, "increment_trade_count"), \
         mock.patch.object(trading, "detect_regime", return_value=0), \
         mock.patch.object(trading, "production_models", {
             0: {"model": type("M", (), {"predict": lambda self, X: [0.5]})(), "features": ["close"]}
         }), \
         mock.patch.object(trading, "RiskManager") as MockRM, \
         mock.patch.object(trading, "IDManager") as MockIDM, \
         mock.patch.object(trading, "USE_MOCK_MT5", True), \
         mock.patch.object(trading, "get_today_symbols", return_value=["EURUSD"]):

        MockRM.return_value.get_lot.return_value = 0.01
        MockRM.return_value.risk_approve_intent.return_value = True
        MockIDM.return_value.next.return_value = "SID"

        trading.trading_job()

    assert calls, "No trade events were logged"
    statuses = [c.get("status") for c in calls]
    assert "executed_pending_close" in statuses, f"Expected executed_pending_close in {statuses}"
    assert "closed" not in statuses, f"Trade should not be in 'closed' state yet"
